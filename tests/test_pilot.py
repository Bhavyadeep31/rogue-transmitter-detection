"""End-to-end tests for SigMF IO, DSP measurements, unfamiliar-friendly review, and replay."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from rogue_detector.dsp import assess_receiver_health, compute_spectrum_summary, segment_active_events
from rogue_detector.pilot import replay_sigmf_recording
from rogue_detector.pilot_fixture import generate_pilot_sigmf_fixture
from rogue_detector.review import (
    InventoryRecord,
    default_frozen_inventory_v1,
    reconcile_inventory_with_friendly_station,
)
from rogue_detector.sigmf_io import CaptureSegment, read_sigmf, write_sigmf


class PilotPipelineTests(unittest.TestCase):
    def test_sigmf_roundtrip_and_hash_validation(self) -> None:
        rng = np.random.default_rng(7)
        iq = (rng.normal(0.0, 0.2, 1024) + 1j * rng.normal(0.0, 0.2, 1024)).astype(np.complex64)
        with tempfile.TemporaryDirectory() as tmp:
            stem = Path(tmp) / "capture_cf32"
            data_path, _ = write_sigmf(
                stem,
                iq,
                sample_rate_hz=15_360_000.0,
                center_frequency_hz=3_650_000_000.0,
                capture_id="test-cap",
                simulated=True,
                captures=[
                    CaptureSegment(0, 3_650_000_000.0, overflow_before_segment=False),
                    CaptureSegment(512, 3_650_000_000.0, overflow_before_segment=True, dropped_samples_estimate=100),
                ],
            )
            loaded = read_sigmf(data_path, verify_hash=True)
            np.testing.assert_allclose(loaded.samples, iq, atol=1e-6)
            self.assertEqual(loaded.metadata.overflow_count, 1)
            self.assertEqual(loaded.metadata.gap_sample_starts, [512])

            # Corrupt 1 byte and verify SHA-512 check catches it.
            raw = bytearray(data_path.read_bytes())
            raw[0] ^= 0xFF
            data_path.write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                read_sigmf(data_path, verify_hash=True)

            # Verify ci16_le round-trip.
            stem16 = Path(tmp) / "capture_ci16"
            data16, _ = write_sigmf(
                stem16,
                iq,
                sample_rate_hz=15_360_000.0,
                center_frequency_hz=3_650_000_000.0,
                capture_id="test-cap-16",
                simulated=True,
                datatype="ci16_le",
            )
            loaded16 = read_sigmf(data16, verify_hash=True)
            np.testing.assert_allclose(loaded16.samples, iq, atol=2e-4)

    def test_pilot_fixture_replay_without_models_and_reconciliation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stem = Path(tmp) / "pilot_sim"
            data_path, _, _, _ = generate_pilot_sigmf_fixture(stem, seed=7)

            # Replay with NO AI models loaded: must honestly report model_missing, never invent predictions.
            inv_v1 = default_frozen_inventory_v1()
            rep_v1 = replay_sigmf_recording(data_path, nr_model=None, amc_bundle=None, inventory=inv_v1)
            self.assertTrue(rep_v1["simulated"])
            self.assertGreaterEqual(rep_v1["event_count"], 7)

            for ev in rep_v1["events"]:
                self.assertEqual(ev["learned_models"]["nr_sync_cnn"]["predicted_class"], "model_missing")
                self.assertEqual(ev["learned_models"]["amc_isolated"]["modulation"], "model_missing")
                self.assertFalse(ev["review"]["auto_labeled_rogue"])

            # Verify known PCI 793 matched v1 inventory.
            e793 = [e for e in rep_v1["events"] if e["nr_verifier"]["pci"] == 793]
            self.assertEqual(len(e793), 1)
            self.assertEqual(e793[0]["review"]["authorization_status"], "authorized_within_record_scope")

            # Verify hidden friendly PCI 351 is marked unfamiliar_authorization_pending (never rogue).
            e351 = [e for e in rep_v1["events"] if e["nr_verifier"]["pci"] == 351]
            self.assertEqual(len(e351), 1)
            self.assertEqual(e351[0]["review"]["authorization_status"], "unfamiliar_authorization_pending")

            # Verify tone center offset accuracy (+2.50 MHz).
            tone_evs = [
                e for e in rep_v1["events"]
                if abs(e["signal_processing"]["center_offset_hz"] - 2_500_000.0) < 100_000.0
            ]
            self.assertEqual(len(tone_evs), 1)
            self.assertLess(tone_evs[0]["signal_processing"]["occupied_bw_99_hz"], 200_000.0)

            # Verify receiver/capture fault flags (clipped, overflow gap, truncated edge).
            all_flags = {f for e in rep_v1["events"] for f in e["signal_processing"]["validity_flags"]}
            self.assertIn("clipped", all_flags)
            self.assertIn("overflow_gap_inside_event", all_flags)
            self.assertIn("truncated_at_recording_boundary", all_flags)

            # Reconcile PCI 351 in v2 and verify replay updates status while preserving v1 immutability.
            inv_v2 = reconcile_inventory_with_friendly_station(
                inv_v1,
                InventoryRecord(
                    record_id="OWN-351-B",
                    operator="Simulated-Operator-Beta",
                    pci=351,
                    sync_reference_hz=3_654_100_000.0,
                    freq_tolerance_hz=250_000.0,
                    expected_power_range_dbfs=(-30.0, -4.0),
                ),
            )
            rep_v2 = replay_sigmf_recording(data_path, nr_model=None, amc_bundle=None, inventory=inv_v2)
            e351_v2 = [e for e in rep_v2["events"] if e["nr_verifier"]["pci"] == 351]
            self.assertEqual(len(e351_v2), 1)
            self.assertEqual(e351_v2[0]["review"]["authorization_status"], "authorized_within_record_scope")
            # Original v1 record remains unchanged.
            self.assertEqual(e351[0]["review"]["authorization_status"], "unfamiliar_authorization_pending")

    def test_receiver_health_on_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stem = Path(tmp) / "pilot_sim"
            data_path, _, _, _ = generate_pilot_sigmf_fixture(stem, seed=7)
            rec = read_sigmf(data_path)
            health = assess_receiver_health(rec)
            self.assertTrue(health.finite_ok)
            self.assertGreater(health.clipped_samples, 0)
            self.assertEqual(health.overflow_count, 1)
            spec = compute_spectrum_summary(rec.samples, rec.metadata.sample_rate_hz, rec.metadata.center_frequency_hz)
            segs = segment_active_events(rec, spec)
            self.assertGreaterEqual(len(segs), 7)


if __name__ == "__main__":
    unittest.main()
