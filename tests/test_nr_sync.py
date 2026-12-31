"""Unit and functional tests for reconstructed 3GPP TS 38.211 30 kHz NR PSS/SSS verifier."""

from __future__ import annotations

import unittest

import numpy as np

from rogue_detector.nr_sync import (
    generate_pss_sequence,
    generate_sss_sequence,
    synthesize_non_nr_ofdm_burst,
    synthesize_nr_ssb_burst,
    verify_nr_sync_window,
)
from rogue_detector.pilot_fixture import run_passband_recentering_disproof_test


class NRSyncTests(unittest.TestCase):
    def test_pss_sequence_length_and_low_cross_correlation(self) -> None:
        seqs = [generate_pss_sequence(n) for n in (0, 1, 2)]
        for seq in seqs:
            self.assertEqual(seq.shape, (127,))
            self.assertTrue(np.all(np.isin(seq, (-1.0, 1.0))))
            self.assertAlmostEqual(float(np.dot(seq, seq)), 127.0)
        # Circularly shifted m-sequences have cross-correlation -1/127.
        for i in range(3):
            for j in range(i + 1, 3):
                self.assertAlmostEqual(float(np.dot(seqs[i], seqs[j])), -1.0)

    def test_sss_distinct_across_pcis(self) -> None:
        s_793 = generate_sss_sequence(793 // 3, 793 % 3)
        s_351 = generate_sss_sequence(351 // 3, 351 % 3)
        self.assertEqual(s_793.shape, (127,))
        self.assertEqual(s_351.shape, (127,))
        self.assertLess(abs(float(np.dot(s_793, s_351))) / 127.0, 0.25)

    def test_detects_exact_pcis_with_offset_phase_and_noise(self) -> None:
        fs = 15_360_000.0
        rng = np.random.default_rng(123)
        for pci in (0, 351, 793, 1007):
            burst = synthesize_nr_ssb_burst(pci, sample_rate_hz=fs, rng=rng)
            # Embed with random start offset, random phase rotation, and 12 dB SNR AWGN.
            win = (
                rng.normal(0.0, 0.05, 2560) + 1j * rng.normal(0.0, 0.05, 2560)
            ).astype(np.complex64)
            phase = np.exp(1j * rng.uniform(-np.pi, np.pi))
            start = int(rng.integers(20, 280))
            win[start : start + burst.size] += (0.4 * burst * phase).astype(np.complex64)
            res = verify_nr_sync_window(win, fs, center_frequency_hz=3_650_000_000.0)
            self.assertTrue(res.detected, f"Failed to detect PCI {pci}: {res}")
            self.assertEqual(res.pci, pci)
            self.assertGreaterEqual(res.margin_db, 6.0)

    def test_zero_false_positives_on_noise_and_non_nr_ofdm(self) -> None:
        fs = 15_360_000.0
        rng = np.random.default_rng(99)
        for _ in range(25):
            noise = (rng.normal(0.0, 0.1, 2560) + 1j * rng.normal(0.0, 0.1, 2560)).astype(np.complex64)
            res = verify_nr_sync_window(noise, fs, cfo_grid_hz=(0.0, -3000.0, 3000.0))
            self.assertFalse(res.detected, f"False NR sync detection on pure noise: {res}")

        for _ in range(25):
            ofdm = synthesize_non_nr_ofdm_burst(fs, num_symbols=4, rng=rng)
            win = np.zeros(2560, dtype=np.complex64)
            win[100 : 100 + ofdm.size] = ofdm
            res = verify_nr_sync_window(win, fs, cfo_grid_hz=(0.0, -3000.0, 3000.0))
            self.assertFalse(res.detected, f"False NR sync detection on non-NR OFDM: {res}")

    def test_passband_recentering_disproof(self) -> None:
        res = run_passband_recentering_disproof_test(seed=7)
        self.assertFalse(res["naive_decimate_first"]["detected"])
        self.assertTrue(res["recenter_before_decimate"]["detected"])
        self.assertEqual(res["recenter_before_decimate"]["pci"], 793)
        self.assertTrue(res["passed"])


if __name__ == "__main__":
    unittest.main()
