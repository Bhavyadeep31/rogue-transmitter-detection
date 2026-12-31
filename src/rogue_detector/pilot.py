"""End-to-end offline SigMF Pilot orchestrator (Replay + NR-01 + AMC-01 + Review).

Exercises the exact input contract planned for a future USRP B210 / GNU Radio
receive-only stream, while keeping simulated assumptions and disproof checks
explicit in every saved report.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from rogue_detector.dsp import (
    assess_receiver_health,
    compute_spectrum_summary,
    receiver_health_to_dict,
    segment_active_events,
    translate_frequency,
)
from rogue_detector.nr_pilot_ai import (
    CompactNR1DCNN,
    predict_amc01_event,
    predict_nr01_event,
    run_nr01_pilot_experiment,
    train_amc01_isolated_baseline,
)
from rogue_detector.nr_sync import NRSyncResult, verify_nr_sync_window
from rogue_detector.pilot_fixture import (
    generate_pilot_sigmf_fixture,
    run_passband_recentering_disproof_test,
)
from rogue_detector.review import (
    InventoryRecord,
    ReferenceInventory,
    default_frozen_inventory_v1,
    evaluate_event_review,
    reconcile_inventory_with_friendly_station,
)
from rogue_detector.sigmf_io import read_sigmf


def _verify_event_nr_with_coarse_search(
    iq_slice: np.ndarray,
    sample_rate_hz: float,
    center_frequency_hz: float,
    dsp_center_offset_hz: float,
    dsp_mid_offset_hz: float,
    occupied_bw_99_hz: float,
) -> tuple[NRSyncResult, float]:
    """Run 3GPP PSS/SSS verification around the DSP-estimated frequency offset.

    Searches candidate offsets near the DSP centroid and 99%-OBW midpoint (plus
    +/-1..2 subcarrier steps of 30 kHz) so mild noise-induced centroid jitter
    does not break subcarrier alignment.
    """
    if occupied_bw_99_hz < 2_000_000.0:
        # Narrowband signal cannot contain a 3.81 MHz PSS/SSS sync block; still run one quick check at centroid.
        res = verify_nr_sync_window(
            iq_slice,
            sample_rate_hz,
            center_frequency_hz=center_frequency_hz,
            recenter_offset_hz=dsp_center_offset_hz,
            cfo_grid_hz=(0.0,),
        )
        return res, dsp_center_offset_hz

    base_offsets: list[float] = [dsp_mid_offset_hz, dsp_center_offset_hz]
    # Add rounded 10 kHz and 30 kHz grid candidates around midpoint.
    rounded_100k = round(dsp_mid_offset_hz / 100_000.0) * 100_000.0
    if rounded_100k not in base_offsets:
        base_offsets.append(rounded_100k)
    candidates: list[float] = []
    for base in base_offsets:
        for delta in (0.0, -30_000.0, 30_000.0, -60_000.0, 60_000.0, -15_000.0, 15_000.0):
            val = round(base + delta, 1)
            if val not in candidates:
                candidates.append(val)

    best_res: NRSyncResult | None = None
    best_off = dsp_mid_offset_hz
    for off in candidates:
        res = verify_nr_sync_window(
            iq_slice,
            sample_rate_hz,
            center_frequency_hz=center_frequency_hz,
            recenter_offset_hz=off,
            cfo_grid_hz=(0.0, -5_000.0, 5_000.0, -10_000.0, 10_000.0),
        )
        if best_res is None or (res.pss_score * res.sss_score) > (best_res.pss_score * best_res.sss_score):
            best_res = res
            best_off = off
        if res.detected and res.sss_score > 0.75:
            return res, off

    assert best_res is not None
    return best_res, best_off


def replay_sigmf_recording(
    sigmf_base_path: str | Path,
    *,
    nr_model: CompactNR1DCNN | None = None,
    amc_bundle: dict[str, Any] | None = None,
    inventory: ReferenceInventory | None = None,
    verify_hash: bool = True,
) -> dict[str, Any]:
    """Replay one SigMF recording through receiver health, DSP, AI, NR verifier, and review."""
    recording = read_sigmf(sigmf_base_path, verify_hash=verify_hash)
    health = assess_receiver_health(recording)
    spectrum = compute_spectrum_summary(
        recording.samples,
        recording.metadata.sample_rate_hz,
        recording.metadata.center_frequency_hz,
        fft_size=512,
        hop_size=256,
    )
    segments = segment_active_events(recording, spectrum)
    active_inventory = inventory if inventory is not None else default_frozen_inventory_v1()

    iq = recording.samples
    fs = recording.metadata.sample_rate_hz
    fc = recording.metadata.center_frequency_hz
    gap_starts = recording.metadata.gap_sample_starts

    event_records: list[dict[str, Any]] = []
    for seg in segments:
        # Take a safe analysis slice (padded up to 160 samples without crossing recording edges or overflow gaps).
        pad = 160
        slice_start = max(0, seg.start_sample - pad)
        slice_end = min(iq.size, seg.end_sample + pad)
        for g in gap_starts:
            if slice_start < g <= seg.start_sample:
                slice_start = g
            if seg.end_sample <= g < slice_end:
                slice_end = g
        raw_slice = iq[slice_start:slice_end]

        mid_offset = 0.5 * ((seg.lower_edge_hz - fc) + (seg.upper_edge_hz - fc))
        has_fault = any(
            flag in seg.validity_flags
            for flag in ("clipped", "overflow_gap_inside_event", "truncated_at_recording_boundary")
        )

        if has_fault:
            nr_res = NRSyncResult(
                detected=False,
                pci=None,
                nid1=None,
                nid2=None,
                pss_score=0.0,
                sss_score=0.0,
                margin_db=0.0,
                timing_offset_samples=None,
                fine_cfo_hz=0.0,
                sync_reference_hz=None,
                note=f"Skipped NR confirmation due to receiver/capture fault: {', '.join(seg.validity_flags)}.",
            )
            used_offset = seg.center_offset_hz
        else:
            nr_res, used_offset = _verify_event_nr_with_coarse_search(
                raw_slice,
                fs,
                fc,
                seg.center_offset_hz,
                mid_offset,
                seg.occupied_bw_99_hz,
            )

        recentered_slice = translate_frequency(raw_slice, fs, used_offset, start_sample=slice_start)

        if nr_model is None:
            nr_pred: dict[str, Any] = {
                "model_id": None,
                "predicted_class": "model_missing",
                "confidence": 0.0,
                "class_scores": {},
                "abstained": True,
                "rejection_reason": "no_nr_model_loaded",
            }
        elif has_fault:
            nr_pred = {
                "model_id": "nr01-compact-1d-cnn-v1",
                "predicted_class": "unknown",
                "confidence": 0.0,
                "class_scores": {},
                "abstained": True,
                "rejection_reason": f"receiver_or_capture_fault:{','.join(seg.validity_flags)}",
            }
        else:
            nr_pred = predict_nr01_event(nr_model, recentered_slice)

        if amc_bundle is None:
            amc_pred: dict[str, Any] = {
                "model_id": None,
                "modulation": "model_missing",
                "confidence": 0.0,
                "rejection_reason": "no_amc_model_loaded",
            }
        else:
            amc_pred = predict_amc01_event(
                amc_bundle,
                recentered_slice,
                occupied_bw_99_hz=seg.occupied_bw_99_hz,
                nr_sync_detected=nr_res.detected,
                nr_model_class=str(nr_pred.get("predicted_class", "unknown")),
                validity_flags=seg.validity_flags,
            )

        record = evaluate_event_review(
            metadata=recording.metadata,
            segment=seg,
            nr_result=nr_res,
            nr_model_pred=nr_pred,
            amc_pred=amc_pred,
            inventory=active_inventory,
        )
        event_records.append(record)

    # Compact decimated spectrogram grid for lightweight JSON/dashboard inspection.
    stft_freq_step = max(1, spectrum.stft_freqs_hz.size // 128)
    stft_time_step = max(1, spectrum.stft_times_s.size // 140)
    compact_spectrum = {
        "fft_size": spectrum.fft_size,
        "hop_size": spectrum.hop_size,
        "window": spectrum.window_name,
        "noise_floor_dbfs": round(spectrum.noise_floor_dbfs, 2),
        "psd_freqs_mhz": [round(float((fc + f) / 1e6), 4) for f in spectrum.psd_freqs_hz[::2]],
        "psd_dbfs": [round(float(v), 2) for v in spectrum.psd_dbfs_per_bin[::2]],
        "stft_times_ms": [round(float(t * 1e3), 4) for t in spectrum.stft_times_s[::stft_time_step]],
        "stft_freqs_mhz": [round(float((fc + f) / 1e6), 4) for f in spectrum.stft_freqs_hz[::stft_freq_step]],
        "stft_power_db": [
            [round(float(v), 1) for v in row[::stft_freq_step]]
            for row in spectrum.stft_power_db[::stft_time_step]
        ],
    }

    return {
        "capture_id": recording.metadata.capture_id,
        "simulated": recording.metadata.simulated,
        "sigmf_data_path": str(recording.data_path),
        "sigmf_meta_path": str(recording.meta_path),
        "sha512": recording.metadata.sha512,
        "inventory_version": active_inventory.version,
        "receiver_health": receiver_health_to_dict(health),
        "event_count": len(event_records),
        "events": event_records,
        "spectrum": compact_spectrum,
    }


def _write_events_csv(events: list[dict[str, Any]], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "event_id",
        "start_sample",
        "end_sample",
        "start_time_us",
        "duration_us",
        "center_freq_mhz",
        "center_offset_mhz",
        "obw_99_mhz",
        "rel_power_dbfs",
        "snr_db",
        "validity_flags",
        "nr_verifier_detected",
        "nr_pci",
        "nr_pss_score",
        "nr_sss_score",
        "nr_cnn_class",
        "nr_cnn_conf",
        "amc_modulation",
        "inferred_technology",
        "inventory_version",
        "inventory_match",
        "anomaly_flag",
        "authorization_status",
        "auto_labeled_rogue",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for ev in events:
            sp = ev["signal_processing"]
            lm = ev["learned_models"]
            nv = ev["nr_verifier"]
            rv = ev["review"]
            writer.writerow(
                {
                    "event_id": ev["event_id"],
                    "start_sample": ev["receiver"]["start_sample"],
                    "end_sample": ev["receiver"]["end_sample"],
                    "start_time_us": sp["start_time_us"],
                    "duration_us": sp["duration_us"],
                    "center_freq_mhz": round(sp["center_frequency_hz"] / 1e6, 4),
                    "center_offset_mhz": round(sp["center_offset_hz"] / 1e6, 4),
                    "obw_99_mhz": round(sp["occupied_bw_99_hz"] / 1e6, 4),
                    "rel_power_dbfs": sp["relative_power_dbfs"],
                    "snr_db": sp["estimated_snr_db"],
                    "validity_flags": "|".join(sp["validity_flags"]),
                    "nr_verifier_detected": nv["detected"],
                    "nr_pci": nv["pci"] if nv["pci"] is not None else "",
                    "nr_pss_score": nv["pss_score"],
                    "nr_sss_score": nv["sss_score"],
                    "nr_cnn_class": lm["nr_sync_cnn"]["predicted_class"],
                    "nr_cnn_conf": lm["nr_sync_cnn"]["confidence"],
                    "amc_modulation": lm["amc_isolated"]["modulation"],
                    "inferred_technology": lm["inferred_technology"],
                    "inventory_version": rv["inventory_version"],
                    "inventory_match": rv["inventory_match"],
                    "anomaly_flag": rv["anomaly_flag"],
                    "authorization_status": rv["authorization_status"],
                    "auto_labeled_rogue": rv["auto_labeled_rogue"],
                }
            )


def run_full_pilot(
    *,
    fixture_stem: str | Path = "data/generated/pilot/pilot_n78_sim",
    output_dir: str | Path = "outputs/pilot",
    model_dir: str | Path = "models",
    seed: int = 7,
    nr_epochs: int = 12,
) -> dict[str, Any]:
    """Execute the complete reproducible offline Pilot and write all traceable reports."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m_dir = Path(model_dir)
    m_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate deterministic SigMF fixture.
    data_path, meta_path, truth_path, truths = generate_pilot_sigmf_fixture(fixture_stem, seed=seed)

    # 2. Train & evaluate NR-01 (3-way comparison + controls) and separate AMC-01 baseline.
    nr_model, nr01_report = run_nr01_pilot_experiment(
        m_dir / "nr01_pilot_1d_cnn.pt",
        seed=seed,
        epochs=nr_epochs,
    )
    amc_bundle, amc01_report = train_amc01_isolated_baseline(
        m_dir / "amc01_pilot_rf.joblib",
        seed=seed,
    )

    # 3. Replay with frozen v1 inventory (PCI 351 is hidden -> must stay unfamiliar_authorization_pending).
    inv_v1 = default_frozen_inventory_v1()
    replay_v1 = replay_sigmf_recording(
        data_path,
        nr_model=nr_model,
        amc_bundle=amc_bundle,
        inventory=inv_v1,
    )

    # 4. Simulate human reviewer reconciling PCI 351 against commissioning records -> v2 replay.
    inv_v2 = reconcile_inventory_with_friendly_station(
        inv_v1,
        InventoryRecord(
            record_id="OWN-351-B",
            operator="Simulated-Operator-Beta",
            pci=351,
            sync_reference_hz=3_654_100_000.0,
            freq_tolerance_hz=250_000.0,
            expected_power_range_dbfs=(-30.0, -4.0),
            notes="Newly commissioned friendly gNB reconciled by reviewer after checking owner records.",
        ),
        new_version="inv-sim-v2-reconciled",
    )
    replay_v2 = replay_sigmf_recording(
        data_path,
        nr_model=nr_model,
        amc_bundle=amc_bundle,
        inventory=inv_v2,
    )

    # Compute reconciliation delta without altering v1 audit record.
    reconciliation_changes: list[dict[str, Any]] = []
    for ev1, ev2 in zip(replay_v1["events"], replay_v2["events"]):
        if ev1["review"]["authorization_status"] != ev2["review"]["authorization_status"]:
            reconciliation_changes.append(
                {
                    "event_id": ev1["event_id"],
                    "pci": ev1["nr_verifier"]["pci"],
                    "before_inventory": ev1["review"]["inventory_version"],
                    "before_status": ev1["review"]["authorization_status"],
                    "after_inventory": ev2["review"]["inventory_version"],
                    "after_status": ev2["review"]["authorization_status"],
                    "matched_record_id": ev2["review"]["matched_record_id"],
                }
            )

    # 5. Run passband-recentering disproof test (Orange -39.44 MHz lesson).
    passband_disproof = run_passband_recentering_disproof_test(seed=seed)

    # 6. Check core pilot acceptance criteria automatically.
    pci_793_v1 = [e for e in replay_v1["events"] if e["nr_verifier"]["pci"] == 793]
    pci_351_v1 = [e for e in replay_v1["events"] if e["nr_verifier"]["pci"] == 351]
    pci_351_v2 = [e for e in replay_v2["events"] if e["nr_verifier"]["pci"] == 351]
    any_auto_rogue = any(e["review"]["auto_labeled_rogue"] for e in replay_v1["events"])
    clipped_flagged = any("clipped" in e["signal_processing"]["validity_flags"] for e in replay_v1["events"])
    gap_flagged = any("overflow_gap_inside_event" in e["signal_processing"]["validity_flags"] for e in replay_v1["events"])
    trunc_flagged = any("truncated_at_recording_boundary" in e["signal_processing"]["validity_flags"] for e in replay_v1["events"])

    # Check tone center-frequency measurement error against GT-01 (+2.50 MHz).
    tone_events = [e for e in replay_v1["events"] if abs(e["signal_processing"]["center_offset_hz"] - 2_500_000.0) < 200_000.0]
    tone_freq_error_hz = (
        abs(tone_events[0]["signal_processing"]["center_offset_hz"] - 2_500_000.0)
        if tone_events
        else None
    )

    acceptance_checks = {
        "known_nr_pci_793_matched_v1": bool(
            pci_793_v1 and pci_793_v1[0]["review"]["authorization_status"] == "authorized_within_record_scope"
        ),
        "hidden_friendly_pci_351_unfamiliar_pending_v1": bool(
            pci_351_v1 and pci_351_v1[0]["review"]["authorization_status"] == "unfamiliar_authorization_pending"
        ),
        "zero_auto_labeled_rogue": not any_auto_rogue,
        "reconciliation_resolves_pci_351_v2": bool(
            pci_351_v2 and pci_351_v2[0]["review"]["authorization_status"] == "authorized_within_record_scope"
        ),
        "receiver_faults_flagged": bool(clipped_flagged and gap_flagged and trunc_flagged),
        "tone_center_freq_error_hz": round(tone_freq_error_hz, 1) if tone_freq_error_hz is not None else None,
        "passband_recentering_disproof_passed": bool(passband_disproof["passed"]),
        "waveform_swap_control_passed": bool(nr01_report["controls"]["waveform_swap_metadata_control"]["passed"]),
    }

    full_report: dict[str, Any] = {
        "pilot_version": "pilot-n78-offline-v1",
        "simulated_only": True,
        "seed": seed,
        "fixture": {
            "sigmf_data": str(data_path),
            "sigmf_meta": str(meta_path),
            "ground_truth": str(truth_path),
            "injected_event_count": len(truths),
        },
        "nr01_experiment": nr01_report,
        "amc01_experiment": amc01_report,
        "passband_recentering_disproof": passband_disproof,
        "replay_v1_frozen_inventory": replay_v1,
        "replay_v2_reconciled_inventory": {
            "inventory_version": replay_v2["inventory_version"],
            "event_count": replay_v2["event_count"],
            "events": replay_v2["events"],
        },
        "reconciliation_changes": reconciliation_changes,
        "acceptance_checks": acceptance_checks,
        "artificial_assumptions": [
            "All signals in this pilot are simulated baseband I/Q (no over-the-air RF channel or live B210 capture yet).",
            "NR SSB uses exact 3GPP TS 38.211 PSS/SSS sequences with synthetic QPSK PBCH placeholders; no MIB/SIB1 decoding.",
            "Power is relative digital full-scale (dBFS), not calibrated antenna field strength (dBm).",
            "Reference inventory entries are synthetic stand-ins for verified operator commissioning records.",
        ],
    }

    report_path = out_dir / "pilot_report.json"
    report_path.write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")
    _write_events_csv(replay_v1["events"], out_dir / "events_v1.csv")
    _write_events_csv(replay_v2["events"], out_dir / "events_v2_reconciled.csv")
    return full_report
