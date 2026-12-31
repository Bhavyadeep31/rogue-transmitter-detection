"""Reference inventory, decision separation, and unfamiliar-friendly review workflow.

Implements the Section 10 field contract and Section 12 acceptance test from
ANTIGRAVITY_HANDOFF.md:
- Separates waveform/NR detection, anomaly flagging, inventory match, and
  authorization status into independent fields.
- A real NR signal absent from the frozen inventory MUST remain
  `unfamiliar_authorization_pending` (never auto-escalated to `rogue`).
- Reviewer reconciliation updates the inventory version and replays the capture
  while preserving the original decision log intact.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rogue_detector.dsp import DetectedSegment
from rogue_detector.nr_sync import NRSyncResult, nr_sync_to_dict
from rogue_detector.sigmf_io import SigMFMetadata


@dataclass(frozen=True)
class InventoryRecord:
    """One authorized transmitter record from an external commissioning inventory."""

    record_id: str
    operator: str
    pci: int
    sync_reference_hz: float
    freq_tolerance_hz: float
    expected_power_range_dbfs: tuple[float, float]
    status: str = "authorized_within_scope"
    notes: str = ""


@dataclass(frozen=True)
class ReferenceInventory:
    """Versioned snapshot of known authorized transmitters."""

    version: str
    records: tuple[InventoryRecord, ...]


def default_frozen_inventory_v1() -> ReferenceInventory:
    """Frozen v1 inventory containing PCI 793 (PCI 351 is deliberately hidden for acceptance testing)."""
    return ReferenceInventory(
        version="inv-sim-v1-frozen",
        records=(
            InventoryRecord(
                record_id="OWN-793-A",
                operator="Simulated-Operator-Alpha",
                pci=793,
                sync_reference_hz=3_648_200_000.0,
                freq_tolerance_hz=250_000.0,
                expected_power_range_dbfs=(-30.0, -4.0),
                notes="Simulated authorized n78 gNB used in pilot replay.",
            ),
        ),
    )


def reconcile_inventory_with_friendly_station(
    base_inventory: ReferenceInventory,
    new_record: InventoryRecord,
    *,
    new_version: str = "inv-sim-v2-reconciled",
) -> ReferenceInventory:
    """Create a new versioned inventory snapshot after human reconciliation (never mutates v1)."""
    return ReferenceInventory(
        version=new_version,
        records=base_inventory.records + (new_record,),
    )


def evaluate_event_review(
    *,
    metadata: SigMFMetadata,
    segment: DetectedSegment,
    nr_result: NRSyncResult,
    nr_model_pred: dict[str, Any],
    amc_pred: dict[str, Any],
    inventory: ReferenceInventory,
) -> dict[str, Any]:
    """Assemble the full Section 10 traceable event contract and Section 12 review disposition."""
    has_fault = any(
        flag in segment.validity_flags
        for flag in ("clipped", "overflow_gap_inside_event", "truncated_at_recording_boundary")
    )

    # Independent status fields (never conflate anomaly with unauthorized/rogue).
    if has_fault:
        technology = "unresolved_due_to_receiver_fault"
        nr_status = "insufficient_evidence"
        inventory_match = "not_evaluated_fault"
        anomaly_flag = True
        anomaly_reason = f"Receiver/capture fault flags: {', '.join(segment.validity_flags)}"
        authorization_status = "insufficient_evidence"
        review_disposition = "check_receiver_chain_first"
        matched_record_id = None
    elif nr_result.detected and nr_result.pci is not None:
        technology = "5G_NR_n78_sync_verified"
        nr_status = "pss_sss_verified"
        # Search frozen inventory for matching PCI + frequency tolerance.
        matched: InventoryRecord | None = None
        pci_only_match: InventoryRecord | None = None
        for rec in inventory.records:
            if rec.pci == nr_result.pci:
                pci_only_match = rec
                if (
                    nr_result.sync_reference_hz is not None
                    and abs(nr_result.sync_reference_hz - rec.sync_reference_hz) <= rec.freq_tolerance_hz
                ):
                    matched = rec
                    break

        if matched is not None:
            matched_record_id = matched.record_id
            low_p, high_p = matched.expected_power_range_dbfs
            power_unusual = not (low_p <= segment.relative_power_dbfs <= high_p)
            inventory_match = "matched_current_record"
            anomaly_flag = power_unusual
            anomaly_reason = (
                f"Familiar PCI {nr_result.pci} power {segment.relative_power_dbfs:.1f} dBFS outside expected [{low_p}, {high_p}] dBFS"
                if power_unusual
                else "none"
            )
            authorization_status = "authorized_within_record_scope" if not power_unusual else "review_deviation"
            review_disposition = "no_action_needed" if not power_unusual else "corroborate_familiar_pci_deviation"
        elif pci_only_match is not None:
            matched_record_id = pci_only_match.record_id
            inventory_match = "familiar_pci_unexpected_frequency"
            anomaly_flag = True
            anomaly_reason = (
                f"PCI {nr_result.pci} seen at {nr_result.sync_reference_hz / 1e6:.3f} MHz "
                f"(inventory expects {pci_only_match.sync_reference_hz / 1e6:.3f} MHz); PCI reuse or misconfiguration possible."
            )
            authorization_status = "unknown_requires_corroboration"
            review_disposition = "verify_pci_reuse_or_commissioning"
        else:
            # Core Section 12 rule: valid NR absent from inventory -> unfamiliar, authorization pending!
            matched_record_id = None
            inventory_match = "absent_from_inventory"
            anomaly_flag = True
            anomaly_reason = (
                f"Verified 5G NR sync (PCI {nr_result.pci}) not present in {inventory.version}; "
                "could be a newly commissioned friendly base station."
            )
            authorization_status = "unfamiliar_authorization_pending"
            review_disposition = "reconcile_against_operator_commissioning_records"
    else:
        matched_record_id = None
        if segment.occupied_bw_99_hz < 180_000.0:
            technology = "narrowband_cw_or_unmodulated"
        elif nr_model_pred.get("predicted_class") == "non_nr_ofdm":
            technology = "non_nr_ofdm_signal"
        elif amc_pred.get("modulation") in ("BPSK", "QPSK", "8PSK"):
            technology = "single_carrier_digital"
        else:
            technology = "unclassified_rf_activity"

        nr_status = "no_nr_sync_found"
        inventory_match = "not_in_nr_inventory"
        anomaly_flag = True
        anomaly_reason = f"Non-NR RF activity ({technology}) detected inside monitored n78 slice."
        authorization_status = "unknown_apply_band_policy"
        review_disposition = "human_review_band_policy"

    return {
        "event_id": segment.event_id,
        "receiver": {
            "capture_id": metadata.capture_id,
            "simulated": metadata.simulated,
            "tune_frequency_hz": metadata.center_frequency_hz,
            "sample_rate_hz": metadata.sample_rate_hz,
            "gain_mode": metadata.gain_mode,
            "gain_db": metadata.gain_db,
            "capture_utc": metadata.datetime_utc,
            "overflow_count_in_file": metadata.overflow_count,
            "start_sample": segment.start_sample,
            "end_sample": segment.end_sample,
        },
        "signal_processing": {
            "start_time_us": round(segment.start_time_s * 1e6, 2),
            "duration_us": round(segment.duration_s * 1e6, 2),
            "center_offset_hz": round(segment.center_offset_hz, 1),
            "center_frequency_hz": round(segment.center_frequency_hz, 1),
            "lower_edge_hz": round(segment.lower_edge_hz, 1),
            "upper_edge_hz": round(segment.upper_edge_hz, 1),
            "occupied_bw_99_hz": round(segment.occupied_bw_99_hz, 1),
            "noise_treatment": segment.noise_treatment,
            "relative_power_dbfs": round(segment.relative_power_dbfs, 2),
            "noise_floor_dbfs": round(segment.noise_floor_dbfs, 2),
            "estimated_snr_db": round(segment.estimated_snr_db, 2),
            "peak_amplitude": round(segment.peak_amplitude, 4),
            "clipped_fraction": round(segment.clipped_fraction, 4),
            "gap_affected": segment.gap_affected,
            "truncated_edge": segment.truncated_edge,
            "validity_flags": list(segment.validity_flags),
            "units": "Hz, microseconds, relative dBFS (uncalibrated)",
        },
        "learned_models": {
            "nr_sync_cnn": nr_model_pred,
            "amc_isolated": amc_pred,
            "inferred_technology": technology,
        },
        "nr_verifier": {
            "status": nr_status,
            **nr_sync_to_dict(nr_result),
            "channel_bandwidth_hz": None,
            "channel_bandwidth_note": "Not reported: PSS/SSS alone does not establish carrier channel bandwidth without MIB/SIB1.",
        },
        "review": {
            "inventory_version": inventory.version,
            "inventory_match": inventory_match,
            "matched_record_id": matched_record_id,
            "anomaly_flag": anomaly_flag,
            "anomaly_reason": anomaly_reason,
            "authorization_status": authorization_status,
            "review_disposition": review_disposition,
            "auto_labeled_rogue": False,
            "independent_basis_note": "Spectrum observations flag unfamiliar activity for review; authorization requires verified owner/regulator records.",
        },
    }
