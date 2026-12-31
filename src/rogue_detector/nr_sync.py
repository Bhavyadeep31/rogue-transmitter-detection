"""Reconstructed 3GPP TS 38.211 30 kHz normal-CP 5G NR PSS/SSS generator and verifier.

Reconstruction note:
The original local `nr_sync.py` was not committed to GitHub before the data reset.
This module is a clean reconstruction implementing exact 3GPP TS 38.211 §7.4.2.2.1
(PSS) and §7.4.2.3.1 (SSS) sequences across all 1,008 physical cell IDs (PCIs)
for 30 kHz subcarrier spacing (normal cyclic prefix).

Scope limitation (preserved from handoff):
PSS/SSS correlation verifies NR synchronization burst structure and candidate PCI
only. It performs NO PBCH CRC, MIB, or SIB1 decoding and NEVER establishes base
station authorization or ownership.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from rogue_detector.dsp import translate_frequency


NR_VERIFIER_VERSION = "nr-sync-3gpp-38.211-reconstructed-v1"
NR_SCS_HZ = 30_000.0
SSB_SUBCARRIERS = 240
PSS_SSS_LEN = 127
PSS_SSS_K0 = 56  # Subcarrier index within the 240-SC SSB grid (k = 56..182)


@dataclass(frozen=True)
class NRSyncResult:
    """Result of running the 3GPP PSS/SSS verifier on an I/Q window."""

    detected: bool
    pci: int | None
    nid1: int | None
    nid2: int | None
    pss_score: float
    sss_score: float
    margin_db: float
    timing_offset_samples: int | None
    fine_cfo_hz: float
    sync_reference_hz: float | None
    detector_version: str = NR_VERIFIER_VERSION
    note: str = "PSS/SSS verification only; no PBCH/MIB/SIB1 decoding; does not authenticate transmitter."


def generate_pss_sequence(nid2: int) -> np.ndarray:
    """Generate the exact 127-element BPSK PSS sequence per 3GPP TS 38.211 §7.4.2.2.1."""
    if nid2 not in (0, 1, 2):
        raise ValueError(f"nid2 must be 0, 1, or 2; got {nid2}")
    x = np.zeros(127, dtype=np.int8)
    # [x(6), x(5), x(4), x(3), x(2), x(1), x(0)] = [1, 1, 1, 0, 1, 1, 0]
    x[:7] = [0, 1, 1, 0, 1, 1, 1]
    for i in range(120):
        x[i + 7] = (x[i + 4] + x[i]) & 1
    n = np.arange(127)
    m = (n + 43 * nid2) % 127
    return (1.0 - 2.0 * x[m]).astype(np.float32)


def generate_sss_sequence(nid1: int, nid2: int) -> np.ndarray:
    """Generate the exact 127-element BPSK SSS sequence per 3GPP TS 38.211 §7.4.2.3.1."""
    if not (0 <= nid1 <= 335):
        raise ValueError(f"nid1 must be in 0..335; got {nid1}")
    if nid2 not in (0, 1, 2):
        raise ValueError(f"nid2 must be 0, 1, or 2; got {nid2}")
    x0 = np.zeros(127, dtype=np.int8)
    x1 = np.zeros(127, dtype=np.int8)
    x0[0] = 1
    x1[0] = 1
    for i in range(120):
        x0[i + 7] = (x0[i + 4] + x0[i]) & 1
        x1[i + 7] = (x1[i + 1] + x1[i]) & 1
    m0 = 15 * (nid1 // 112) + 5 * nid2
    m1 = nid1 % 112
    n = np.arange(127)
    seq0 = 1.0 - 2.0 * x0[(n + m0) % 127]
    seq1 = 1.0 - 2.0 * x1[(n + m1) % 127]
    return (seq0 * seq1).astype(np.float32)


def _ofdm_params(sample_rate_hz: float) -> tuple[int, int]:
    """Compute exact 30 kHz SCS FFT size and normal cyclic prefix length."""
    n_fft_float = float(sample_rate_hz) / NR_SCS_HZ
    n_fft = int(round(n_fft_float))
    if abs(n_fft_float - n_fft) > 1e-3 or n_fft < SSB_SUBCARRIERS:
        raise ValueError(
            f"sample_rate_hz={sample_rate_hz} must be an integer multiple of 30 kHz with n_fft >= {SSB_SUBCARRIERS}"
        )
    # Normal CP ratio for 30 kHz SCS (144 / 2048 of useful symbol duration).
    n_cp = int(round(n_fft * 144 / 2048))
    return n_fft, n_cp


def _ssb_fft_bin_indices(n_fft: int, start_sc: int = 0, count: int = SSB_SUBCARRIERS) -> np.ndarray:
    """Map SSB subcarrier indices k in [0..239] to unshifted numpy FFT bin indices."""
    k = np.arange(start_sc, start_sc + count)
    relative = k - (SSB_SUBCARRIERS // 2)  # -120 .. +119 around baseband DC
    return relative % n_fft


def synthesize_nr_ssb_burst(
    pci: int,
    sample_rate_hz: float = 15_360_000.0,
    *,
    rng: np.random.Generator | None = None,
    include_pbch_placeholder: bool = True,
) -> np.ndarray:
    """Synthesize a unit-RMS 4-symbol 30 kHz normal-CP NR SSB burst for a given PCI.

    Symbols:
    - 0: exact 3GPP PSS on k=56..182
    - 1: synthetic QPSK PBCH placeholder on k=0..239
    - 2: exact 3GPP SSS on k=56..182 + synthetic QPSK PBCH on k=0..47, 192..239
    - 3: synthetic QPSK PBCH placeholder on k=0..239
    """
    if not (0 <= pci <= 1007):
        raise ValueError(f"PCI must be in 0..1007; got {pci}")
    nid1, nid2 = divmod(pci, 3)
    n_fft, n_cp = _ofdm_params(sample_rate_hz)
    local_rng = rng if rng is not None else np.random.default_rng(1000 + pci)

    pss = generate_pss_sequence(nid2)
    sss = generate_sss_sequence(nid1, nid2)
    qpsk_alphabet = np.exp(1j * (np.pi / 4.0 + np.arange(4) * (np.pi / 2.0)))

    grid = np.zeros((4, n_fft), dtype=np.complex128)
    sync_bins = _ssb_fft_bin_indices(n_fft, PSS_SSS_K0, PSS_SSS_LEN)
    all_bins = _ssb_fft_bin_indices(n_fft, 0, SSB_SUBCARRIERS)

    grid[0, sync_bins] = pss
    grid[2, sync_bins] = sss

    if include_pbch_placeholder:
        grid[1, all_bins] = local_rng.choice(qpsk_alphabet, size=SSB_SUBCARRIERS)
        grid[3, all_bins] = local_rng.choice(qpsk_alphabet, size=SSB_SUBCARRIERS)
        pbch_low = _ssb_fft_bin_indices(n_fft, 0, 48)
        pbch_high = _ssb_fft_bin_indices(n_fft, 192, 48)
        grid[2, pbch_low] = local_rng.choice(qpsk_alphabet, size=48)
        grid[2, pbch_high] = local_rng.choice(qpsk_alphabet, size=48)

    symbols_td: list[np.ndarray] = []
    for sym in range(4):
        td = np.fft.ifft(grid[sym], n=n_fft)
        with_cp = np.concatenate((td[-n_cp:], td))
        symbols_td.append(with_cp)

    burst = np.concatenate(symbols_td)
    rms = float(np.sqrt(np.mean(np.abs(burst) ** 2)))
    return (burst / max(rms, 1e-12)).astype(np.complex64)


def synthesize_non_nr_ofdm_burst(
    sample_rate_hz: float = 15_360_000.0,
    *,
    num_symbols: int = 4,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize a bandwidth- and power-matched non-NR OFDM burst (hard negative control).

    Uses 240 active subcarriers at 30 kHz spacing with random QPSK/16QAM symbols
    and NO valid 3GPP PSS/SSS sequence.
    """
    n_fft, n_cp = _ofdm_params(sample_rate_hz)
    local_rng = rng if rng is not None else np.random.default_rng(42)
    qpsk = np.exp(1j * (np.pi / 4.0 + np.arange(4) * (np.pi / 2.0)))
    all_bins = _ssb_fft_bin_indices(n_fft, 0, SSB_SUBCARRIERS)

    symbols_td: list[np.ndarray] = []
    for _ in range(num_symbols):
        freq = np.zeros(n_fft, dtype=np.complex128)
        freq[all_bins] = local_rng.choice(qpsk, size=SSB_SUBCARRIERS)
        td = np.fft.ifft(freq, n=n_fft)
        symbols_td.append(np.concatenate((td[-n_cp:], td)))

    burst = np.concatenate(symbols_td)
    rms = float(np.sqrt(np.mean(np.abs(burst) ** 2)))
    return (burst / max(rms, 1e-12)).astype(np.complex64)


@lru_cache(maxsize=8)
def _cached_templates(n_fft: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build normalized time-domain PSS templates and frequency-domain SSS bank."""
    sync_bins = _ssb_fft_bin_indices(n_fft, PSS_SSS_K0, PSS_SSS_LEN)
    pss_td = np.zeros((3, n_fft), dtype=np.complex64)
    pss_fd = np.zeros((3, PSS_SSS_LEN), dtype=np.float32)
    for nid2 in range(3):
        seq = generate_pss_sequence(nid2)
        pss_fd[nid2] = seq
        freq = np.zeros(n_fft, dtype=np.complex128)
        freq[sync_bins] = seq
        td = np.fft.ifft(freq, n=n_fft)
        td /= np.linalg.norm(td)
        pss_td[nid2] = td.astype(np.complex64)

    # Shape: (3, 336, 127)
    sss_bank = np.zeros((3, 336, PSS_SSS_LEN), dtype=np.float32)
    for nid2 in range(3):
        for nid1 in range(336):
            sss_bank[nid2, nid1] = generate_sss_sequence(nid1, nid2)
    sss_bank /= np.sqrt(float(PSS_SSS_LEN))
    return pss_td, pss_fd, sss_bank


def _pss_corr_trace(iq: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Normalized sliding-window correlation magnitude between iq and unit-norm template."""
    n_fft = template.size
    if iq.size < n_fft:
        return np.empty(0, dtype=np.float32)
    # Cross-correlation: sum_{k=0}^{L-1} iq[n + k] * conj(template[k]) via FFT.
    valid_len = iq.size - n_fft + 1
    fft_len = 1 << (iq.size - 1).bit_length()
    spec_x = np.fft.fft(iq.astype(np.complex64), n=fft_len)
    spec_h = np.fft.fft(np.conj(template[::-1]), n=fft_len)
    corr_full = np.fft.ifft(spec_x * spec_h)
    corr = corr_full[n_fft - 1 : n_fft - 1 + valid_len]

    # Running window energy for exact gain-invariant normalization.
    power = (iq.real.astype(np.float64) ** 2) + (iq.imag.astype(np.float64) ** 2)
    csum = np.concatenate(([0.0], np.cumsum(power)))
    win_energy = np.maximum(csum[n_fft:] - csum[:-n_fft], 1e-12)
    return (np.abs(corr) / np.sqrt(win_energy)).astype(np.float32)


def verify_nr_sync_window(
    iq: np.ndarray,
    sample_rate_hz: float,
    *,
    center_frequency_hz: float = 0.0,
    recenter_offset_hz: float = 0.0,
    pss_threshold: float = 0.18,
    sss_threshold: float = 0.35,
    margin_db_threshold: float = 6.0,
    cfo_grid_hz: tuple[float, ...] = (0.0, -3000.0, 3000.0, -6000.0, 6000.0, -10000.0, 10000.0),
) -> NRSyncResult:
    """Verify whether an I/Q window contains a valid 30 kHz normal-CP 5G NR PSS/SSS pair.

    Searches all 1,008 PCIs (3 PSS x 336 SSS). If `recenter_offset_hz` is supplied,
    translates that frequency offset to baseband 0 Hz before correlation.
    """
    samples = np.asarray(iq, dtype=np.complex64).reshape(-1)
    n_fft, n_cp = _ofdm_params(sample_rate_hz)
    min_needed = 3 * n_fft + 2 * n_cp
    if samples.size < min_needed:
        return NRSyncResult(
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
            note=f"Window too short ({samples.size} samples < {min_needed} required for PSS+SSS span).",
        )

    if abs(recenter_offset_hz) > 1e-6:
        samples = translate_frequency(samples, sample_rate_hz, recenter_offset_hz)

    pss_td, pss_fd, sss_bank = _cached_templates(n_fft)
    sync_bins = _ssb_fft_bin_indices(n_fft, PSS_SSS_K0, PSS_SSS_LEN)
    sym_step = n_fft + n_cp
    max_t0 = samples.size - (2 * sym_step + n_fft)

    best_pss = 0.0
    best_sss = 0.0
    best_margin = 0.0
    best_nid1: int | None = None
    best_nid2: int | None = None
    best_t0: int | None = None
    best_cfo = 0.0

    for cfo in cfo_grid_hz:
        cand = translate_frequency(samples, sample_rate_hz, cfo) if abs(cfo) > 1e-6 else samples
        for nid2 in range(3):
            trace = _pss_corr_trace(cand[: max_t0 + n_fft], pss_td[nid2])
            if trace.size == 0:
                continue
            t0 = int(np.argmax(trace))
            pss_val = float(trace[t0])
            if pss_val < max(pss_threshold * 0.75, best_pss * 0.65):
                continue

            # Extract symbol 0 (PSS) and symbol 2 (SSS) useful OFDM parts.
            t2 = t0 + 2 * sym_step
            y_pss = np.fft.fft(cand[t0 : t0 + n_fft], n=n_fft)[sync_bins]
            y_sss = np.fft.fft(cand[t2 : t2 + n_fft], n=n_fft)[sync_bins]

            # Channel phase/amplitude estimate from known PSS removes common phase & mild channel tilt.
            h_est = y_pss * pss_fd[nid2]
            eq_sss = y_sss * np.conj(h_est)
            eq_norm = float(np.linalg.norm(eq_sss))
            if eq_norm < 1e-12:
                continue
            eq_unit = eq_sss / eq_norm

            # Vectorized coherent correlation against all 336 SSS sequences (real part after PSS equalization).
            scores = np.real(sss_bank[nid2] @ eq_unit)
            top_idx = int(np.argmax(scores))
            top_val = float(scores[top_idx])
            # Runner-up magnitude for margin in dB.
            abs_scores = np.abs(scores)
            abs_scores[top_idx] = -1.0
            runner_up = float(np.max(abs_scores))
            margin_db = float(20.0 * np.log10(max(top_val, 1e-6) / max(runner_up, 1e-6)))

            # Rank candidates by combined PSS/SSS quality.
            if (top_val * pss_val) > (best_sss * best_pss):
                best_pss = pss_val
                best_sss = top_val
                best_margin = margin_db
                best_nid1 = top_idx
                best_nid2 = nid2
                best_t0 = t0
                best_cfo = float(cfo)

    detected = bool(
        best_nid1 is not None
        and best_nid2 is not None
        and best_pss >= pss_threshold
        and best_sss >= sss_threshold
        and best_margin >= margin_db_threshold
    )
    pci = (3 * best_nid1 + best_nid2) if (detected and best_nid1 is not None and best_nid2 is not None) else None
    sync_ref = float(center_frequency_hz + recenter_offset_hz + best_cfo) if detected else None

    return NRSyncResult(
        detected=detected,
        pci=pci,
        nid1=best_nid1 if detected else None,
        nid2=best_nid2 if detected else None,
        pss_score=round(best_pss, 4),
        sss_score=round(best_sss, 4),
        margin_db=round(best_margin, 2),
        timing_offset_samples=best_t0 if detected else None,
        fine_cfo_hz=round(best_cfo, 1),
        sync_reference_hz=round(sync_ref, 1) if sync_ref is not None else None,
    )


def nr_sync_to_dict(result: NRSyncResult) -> dict[str, Any]:
    return {
        "detected": result.detected,
        "pci": result.pci,
        "nid1": result.nid1,
        "nid2": result.nid2,
        "pss_score": result.pss_score,
        "sss_score": result.sss_score,
        "margin_db": result.margin_db,
        "timing_offset_samples": result.timing_offset_samples,
        "fine_cfo_hz": result.fine_cfo_hz,
        "sync_reference_hz": result.sync_reference_hz,
        "detector_version": result.detector_version,
        "note": result.note,
    }
