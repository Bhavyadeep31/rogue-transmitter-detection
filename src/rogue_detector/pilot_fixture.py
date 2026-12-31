"""Deterministic offline SigMF pilot fixture with known ground truth and fault controls.

Generates a reproducible simulated baseband recording (`cf32_le` `.sigmf-data` +
`.sigmf-meta`) at 15.36 MS/s centered at 3.650 GHz so the replay pipeline can be
validated end-to-end before a live USRP B210 capture is connected.

Every generated file is explicitly marked `"rogue_detector:simulated": true`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rogue_detector.dsp import translate_frequency
from rogue_detector.nr_sync import synthesize_non_nr_ofdm_burst, synthesize_nr_ssb_burst
from rogue_detector.sigmf_io import CaptureSegment, write_sigmf


PILOT_SAMPLE_RATE_HZ = 15_360_000.0
PILOT_CENTER_FREQ_HZ = 3_650_000_000.0


@dataclass(frozen=True)
class GroundTruthEvent:
    """Known ground-truth specification for one injected event in the pilot fixture."""

    truth_id: str
    kind: str
    description: str
    start_sample: int
    end_sample: int
    center_offset_hz: float
    expected_pci: int | None
    expected_modulation: str
    expected_review_role: str
    notes: str = ""


def _complex_awgn(rng: np.random.Generator, n_samples: int, rms: float) -> np.ndarray:
    scale = rms / np.sqrt(2.0)
    return (rng.normal(0.0, scale, n_samples) + 1j * rng.normal(0.0, scale, n_samples)).astype(np.complex64)


def _synthesize_isolated_qpsk(
    rng: np.random.Generator,
    n_samples: int,
    *,
    samples_per_symbol: int = 16,
) -> np.ndarray:
    """Generate a pulse-shaped (root-raised-cosine-like Hann-smoothed) unit-RMS QPSK burst."""
    n_sym = max(n_samples // samples_per_symbol, 1)
    phases = np.pi / 4.0 + rng.integers(0, 4, size=n_sym) * (np.pi / 2.0)
    symbols = np.exp(1j * phases)
    upsampled = np.repeat(symbols, samples_per_symbol)[:n_samples]
    # Smooth symbol transitions gently so occupied bandwidth is well-confined (~1 MHz at 15.36 MS/s).
    taps = np.hanning(samples_per_symbol)
    taps /= np.sum(taps)
    shaped = np.convolve(upsampled, taps, mode="same")
    rms = float(np.sqrt(np.mean(np.abs(shaped) ** 2)))
    return (shaped / max(rms, 1e-12)).astype(np.complex64)


def generate_pilot_sigmf_fixture(
    output_stem: str | Path,
    *,
    seed: int = 7,
    sample_rate_hz: float = PILOT_SAMPLE_RATE_HZ,
    center_frequency_hz: float = PILOT_CENTER_FREQ_HZ,
) -> tuple[Path, Path, Path, list[GroundTruthEvent]]:
    """Create the deterministic offline SigMF pilot fixture and its ground-truth manifest.

    Timeline (~2.8 ms at 15.36 MS/s = 43,008 samples, ~344 KB on disk):
    - 0 .. 4,095       : Verified background noise (empty interval)
    - 4,096 .. 7,167   : Known CW tone at +2.50 MHz offset (tests freq/OBW accuracy)
    - 9,216 .. 12,287  : Isolated QPSK burst at -3.20 MHz offset (tests AMC-01 slot)
    - 14,336 .. 16,527 : Known authorized-like 5G NR SSB (PCI 793 at -1.80 MHz)
    - 18,944 .. 21,135 : Unfamiliar friendly 5G NR SSB (PCI 351 at +4.10 MHz, hidden from inventory)
    - 23,552 .. 25,743 : Hard negative: Non-NR OFDM burst at -0.60 MHz (same ~7.2 MHz width)
    - 28,160 .. 31,231 : Fault test 1: Clipped CW tone at +1.20 MHz (exceeds full scale -> clipped)
    - 33,280 .. 36,351 : Fault test 2: Burst spanning a recorded UHD overflow gap at sample 34,816
    - 40,448 .. 43,007 : Fault test 3: Truncated burst cut off at recording end boundary
    """
    rng = np.random.default_rng(seed)
    total_samples = 43_008
    noise_rms = 0.018  # ~ -34.9 dBFS broadband noise floor
    iq = _complex_awgn(rng, total_samples, noise_rms)

    truths: list[GroundTruthEvent] = []

    def _inject(
        *,
        truth_id: str,
        kind: str,
        description: str,
        start: int,
        waveform: np.ndarray,
        amplitude: float,
        offset_hz: float,
        expected_pci: int | None,
        expected_modulation: str,
        expected_review_role: str,
        notes: str = "",
        clip_to_full_scale: bool = False,
    ) -> None:
        end = min(start + waveform.size, total_samples)
        seg = waveform[: end - start]
        # Shift baseband waveform UP to +offset_hz using translate_frequency(-offset_hz).
        shifted = translate_frequency(seg, sample_rate_hz, -offset_hz, start_sample=start)
        combined = iq[start:end] + (amplitude * shifted).astype(np.complex64)
        if clip_to_full_scale:
            combined = (
                np.clip(combined.real, -1.0, 1.0) + 1j * np.clip(combined.imag, -1.0, 1.0)
            ).astype(np.complex64)
        iq[start:end] = combined
        truths.append(
            GroundTruthEvent(
                truth_id=truth_id,
                kind=kind,
                description=description,
                start_sample=start,
                end_sample=end,
                center_offset_hz=offset_hz,
                expected_pci=expected_pci,
                expected_modulation=expected_modulation,
                expected_review_role=expected_review_role,
                notes=notes,
            )
        )

    # 1. Known CW tone at +2.50 MHz
    tone = np.ones(3072, dtype=np.complex64) * np.exp(1j * 0.7)
    _inject(
        truth_id="GT-01",
        kind="cw_tone",
        description="Known continuous-wave tone (+2.50 MHz offset)",
        start=4096,
        waveform=tone,
        amplitude=0.22,
        offset_hz=2_500_000.0,
        expected_pci=None,
        expected_modulation="tone",
        expected_review_role="other_technology_or_interference",
        notes="Verifies frequency sign, center accuracy, and narrow occupied bandwidth.",
    )

    # 2. Isolated QPSK burst at -3.20 MHz
    qpsk = _synthesize_isolated_qpsk(rng, 3072, samples_per_symbol=16)
    _inject(
        truth_id="GT-02",
        kind="isolated_qpsk",
        description="Isolated single-carrier QPSK burst (-3.20 MHz offset)",
        start=9216,
        waveform=qpsk,
        amplitude=0.24,
        offset_hz=-3_200_000.0,
        expected_pci=None,
        expected_modulation="QPSK",
        expected_review_role="other_technology_or_interference",
        notes="Exercises isolated single-carrier AMC-01 classification separately from NR sync.",
    )

    # 3. Known authorized-like 5G NR SSB (PCI 793 at -1.80 MHz)
    ssb_known = synthesize_nr_ssb_burst(793, sample_rate_hz=sample_rate_hz, rng=rng)
    _inject(
        truth_id="GT-03",
        kind="nr_ssb_known",
        description="Simulated 30 kHz NR SSB burst — PCI 793 (present in reference inventory)",
        start=14336,
        waveform=ssb_known,
        amplitude=0.26,
        offset_hz=-1_800_000.0,
        expected_pci=793,
        expected_modulation="mixed_or_unresolved",
        expected_review_role="known_nr_matching_inventory",
        notes="Valid NR sync burst whose PCI and frequency match the frozen inventory.",
    )

    # 4. Unfamiliar friendly 5G NR SSB (PCI 351 at +4.10 MHz — HIDDEN from frozen inventory)
    ssb_friendly = synthesize_nr_ssb_burst(351, sample_rate_hz=sample_rate_hz, rng=rng)
    _inject(
        truth_id="GT-04",
        kind="nr_ssb_unfamiliar_friendly",
        description="Simulated 30 kHz NR SSB burst — PCI 351 (legitimate station hidden from inventory)",
        start=18944,
        waveform=ssb_friendly,
        amplitude=0.25,
        offset_hz=4_100_000.0,
        expected_pci=351,
        expected_modulation="mixed_or_unresolved",
        expected_review_role="unfamiliar_authorization_pending",
        notes="Acceptance test: valid NR absent from inventory must stay unfamiliar/pending, never auto-rogue.",
    )

    # 5. Hard negative: Non-NR OFDM burst at -0.60 MHz
    non_nr = synthesize_non_nr_ofdm_burst(sample_rate_hz=sample_rate_hz, num_symbols=4, rng=rng)
    _inject(
        truth_id="GT-05",
        kind="non_nr_ofdm",
        description="Non-NR 240-SC OFDM burst (-0.60 MHz offset, no PSS/SSS)",
        start=23552,
        waveform=non_nr,
        amplitude=0.26,
        offset_hz=-600_000.0,
        expected_pci=None,
        expected_modulation="mixed_or_unresolved",
        expected_review_role="other_technology_or_interference",
        notes="Bandwidth- and power-matched negative control for NR-01.",
    )

    # 6. Fault test 1: Clipped burst at +1.20 MHz
    clipped_tone = np.ones(3072, dtype=np.complex64) * np.exp(1j * 0.25)
    _inject(
        truth_id="GT-06",
        kind="clipped_fault",
        description="Overdriven clipped signal (+1.20 MHz offset)",
        start=28160,
        waveform=clipped_tone,
        amplitude=1.45,
        offset_hz=1_200_000.0,
        expected_pci=None,
        expected_modulation="unresolved_fault",
        expected_review_role="receiver_fault_or_insufficient_evidence",
        notes="ADC saturation check: must be flagged clipped in receiver health and validity flags.",
        clip_to_full_scale=True,
    )

    # 7. Fault test 2: Burst spanning a recorded UHD overflow gap at sample 34,816
    gap_sample = 34_816
    gap_burst = synthesize_non_nr_ofdm_burst(sample_rate_hz=sample_rate_hz, num_symbols=5, rng=rng)
    _inject(
        truth_id="GT-07",
        kind="overflow_gap_fault",
        description="OFDM burst crossing a simulated UHD overflow/sample-drop boundary",
        start=33280,
        waveform=gap_burst,
        amplitude=0.24,
        offset_hz=1_500_000.0,
        expected_pci=None,
        expected_modulation="unresolved_fault",
        expected_review_role="receiver_fault_or_insufficient_evidence",
        notes="Tests discontinuity propagation: event crossing a SigMF capture gap must be flagged.",
    )

    # 8. Fault test 3: Truncated NR-like burst at the end boundary
    trunc_ssb = synthesize_nr_ssb_burst(793, sample_rate_hz=sample_rate_hz, rng=rng)
    # Place only the first ~1,600 samples before recording ends (cuts off symbol 3 and part of symbol 2).
    _inject(
        truth_id="GT-08",
        kind="truncated_edge_fault",
        description="Truncated burst cut off by end of recording",
        start=total_samples - 1600,
        waveform=trunc_ssb,
        amplitude=0.25,
        offset_hz=-2_000_000.0,
        expected_pci=None,
        expected_modulation="unresolved_fault",
        expected_review_role="receiver_fault_or_insufficient_evidence",
        notes="Boundary truncation check: incomplete burst must be flagged truncated_at_recording_boundary.",
    )

    captures = [
        CaptureSegment(
            sample_start=0,
            frequency_hz=center_frequency_hz,
            datetime_utc="2026-12-31T00:00:00.000000Z",
            overflow_before_segment=False,
            note="Initial contiguous simulated capture segment.",
        ),
        CaptureSegment(
            sample_start=gap_sample,
            frequency_hz=center_frequency_hz,
            datetime_utc="2026-12-31T00:00:00.003200Z",
            overflow_before_segment=True,
            dropped_samples_estimate=14_336,
            note="Simulated UHD overflow discontinuity for gap-handling verification.",
        ),
    ]

    annotations = [
        {
            "core:sample_start": t.start_sample,
            "core:sample_count": t.end_sample - t.start_sample,
            "core:freq_lower_edge": center_frequency_hz + t.center_offset_hz - 100_000.0,
            "core:freq_upper_edge": center_frequency_hz + t.center_offset_hz + 100_000.0,
            "core:label": t.kind,
            "core:comment": t.description,
        }
        for t in truths
    ]

    data_path, meta_path = write_sigmf(
        output_stem,
        iq,
        sample_rate_hz=sample_rate_hz,
        center_frequency_hz=center_frequency_hz,
        capture_id="pilot-n78-sim-001",
        simulated=True,
        datatype="cf32_le",
        gain_mode="fixed",
        gain_db=35.0,
        hardware="simulated-n78-baseband-v1",
        description=(
            "Deterministic simulated N78 baseband pilot fixture with known tone, QPSK, "
            "known NR PCI 793, hidden friendly NR PCI 351, non-NR OFDM control, clipping, "
            "overflow gap, and boundary truncation."
        ),
        captures=captures,
        annotations=annotations,
        extra_global={
            "rogue_detector:seed": seed,
            "rogue_detector:artificial_assumptions": [
                "Simulated baseband I/Q with controlled AWGN; not an over-the-air n78 capture.",
                "SSB PBCH payload uses synthetic QPSK placeholders (exact 3GPP PSS/SSS only).",
                "Amplitude is relative dBFS, not calibrated antenna dBm.",
                "No real multipath fading, LO leakage, or RF front-end nonlinearity in main replay fixture.",
            ],
        },
    )

    truth_path = Path(output_stem).with_name(f"{Path(output_stem).stem}_ground_truth.json")
    truth_payload: dict[str, Any] = {
        "capture_id": "pilot-n78-sim-001",
        "simulated": True,
        "seed": seed,
        "sample_rate_hz": sample_rate_hz,
        "center_frequency_hz": center_frequency_hz,
        "total_samples": total_samples,
        "empty_noise_interval": {"start_sample": 0, "end_sample": 4096},
        "overflow_gap_sample": gap_sample,
        "events": [
            {
                "truth_id": t.truth_id,
                "kind": t.kind,
                "description": t.description,
                "start_sample": t.start_sample,
                "end_sample": t.end_sample,
                "center_offset_hz": t.center_offset_hz,
                "center_frequency_hz": center_frequency_hz + t.center_offset_hz,
                "expected_pci": t.expected_pci,
                "expected_modulation": t.expected_modulation,
                "expected_review_role": t.expected_review_role,
                "notes": t.notes,
            }
            for t in truths
        ],
    }
    truth_path.write_text(json.dumps(truth_payload, indent=2) + "\n", encoding="utf-8")
    return data_path, meta_path, truth_path, truths


def run_passband_recentering_disproof_test(seed: int = 7) -> dict[str, Any]:
    """Reproduce the Orange -39.44 MHz passband failure and verify recenter-before-decimate fixes it.

    Synthesizes a wide 61.44 MS/s baseband capture centered at 3.650 GHz with a
    valid NR SSB (PCI 793) located at -19.72 MHz (outside the +/-7.68 MHz passband
    of a naive 4x decimation to 15.36 MS/s).
    - Path A (Naive): decimate 4x around 0 Hz first -> sync burst is filtered away -> 0 detection.
    - Path B (Fixed): translate -19.72 MHz to 0 Hz FIRST, then low-pass filter and decimate 4x
      -> recovers PCI 793 cleanly.
    """
    from rogue_detector.dsp import recenter_and_decimate
    from rogue_detector.nr_sync import verify_nr_sync_window

    rng = np.random.default_rng(seed)
    wide_fs = 61_440_000.0
    decim = 4
    offset_hz = -19_720_000.0  # Well outside +/-7.68 MHz (half of 15.36 MS/s)
    fc = 3_650_000_000.0

    ssb_wide = synthesize_nr_ssb_burst(793, sample_rate_hz=wide_fs, rng=rng)
    pad = 1024
    iq = _complex_awgn(rng, ssb_wide.size + 2 * pad, 0.04)
    shifted = translate_frequency(ssb_wide, wide_fs, -offset_hz, start_sample=pad)
    iq[pad : pad + ssb_wide.size] += (0.35 * shifted).astype(np.complex64)

    # Path A: Naive decimation around 0 Hz (reproduces historical Orange passband error).
    naive_iq, narrow_fs = recenter_and_decimate(iq, wide_fs, target_offset_hz=0.0, decimation_factor=decim)
    naive_res = verify_nr_sync_window(naive_iq, narrow_fs, center_frequency_hz=fc)

    # Path B: Recenter to target offset BEFORE filtering and decimation.
    fixed_iq, narrow_fs = recenter_and_decimate(iq, wide_fs, target_offset_hz=offset_hz, decimation_factor=decim)
    fixed_res = verify_nr_sync_window(fixed_iq, narrow_fs, center_frequency_hz=fc + offset_hz)

    return {
        "test_name": "passband_recentering_disproof",
        "wide_sample_rate_hz": wide_fs,
        "decimated_sample_rate_hz": narrow_fs,
        "center_frequency_hz": fc,
        "injected_offset_hz": offset_hz,
        "injected_pci": 793,
        "naive_decimate_first": {
            "detected": naive_res.detected,
            "pci": naive_res.pci,
            "pss_score": naive_res.pss_score,
            "sss_score": naive_res.sss_score,
        },
        "recenter_before_decimate": {
            "detected": fixed_res.detected,
            "pci": fixed_res.pci,
            "pss_score": fixed_res.pss_score,
            "sss_score": fixed_res.sss_score,
            "margin_db": fixed_res.margin_db,
        },
        "passed": (not naive_res.detected) and fixed_res.detected and (fixed_res.pci == 793),
    }
