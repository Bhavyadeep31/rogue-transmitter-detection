"""DSP measurement, recentering, and receiver-health routines for I/Q replay.

All power measurements are relative to digital full scale (dBFS) unless
external RF chain calibration is explicitly supplied. Every spectrum or
event calculation records its FFT length, window, hop, units, and validity flags.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import signal

from rogue_detector.sigmf_io import SigMFRecording


@dataclass(frozen=True)
class ReceiverHealth:
    """Integrity and receiver-chain summary for one capture."""

    num_samples: int
    duration_s: float
    finite_ok: bool
    clipping_threshold: float
    clipped_samples: int
    clipping_rate: float
    peak_amplitude: float
    overflow_count: int
    gap_sample_starts: tuple[int, ...]
    dropped_samples_estimate: int


@dataclass(frozen=True)
class SpectrumSummary:
    """Numerical PSD and STFT spectrogram arrays with explicit axes and parameters."""

    psd_freqs_hz: np.ndarray
    psd_dbfs_per_bin: np.ndarray
    stft_times_s: np.ndarray
    stft_freqs_hz: np.ndarray
    stft_power_db: np.ndarray
    fft_size: int
    hop_size: int
    window_name: str
    noise_floor_dbfs: float
    sample_rate_hz: float
    center_frequency_hz: float


@dataclass(frozen=True)
class DetectedSegment:
    """One time-segmented active interval with traceable DSP measurements."""

    event_id: str
    start_sample: int
    end_sample: int
    start_time_s: float
    duration_s: float
    center_offset_hz: float
    center_frequency_hz: float
    lower_edge_hz: float
    upper_edge_hz: float
    occupied_bw_99_hz: float
    noise_treatment: str
    relative_power_dbfs: float
    noise_floor_dbfs: float
    estimated_snr_db: float
    peak_amplitude: float
    clipped_fraction: float
    gap_affected: bool
    truncated_edge: bool
    validity_flags: tuple[str, ...]


def assess_receiver_health(
    recording: SigMFRecording,
    *,
    clipping_threshold: float = 0.98,
) -> ReceiverHealth:
    """Check finite values, clipping rate, and SigMF overflow/discontinuity records."""
    iq = recording.samples
    finite_ok = bool(np.isfinite(iq).all())
    peak_i = np.abs(iq.real)
    peak_q = np.abs(iq.imag)
    clipped_mask = (peak_i >= clipping_threshold) | (peak_q >= clipping_threshold)
    clipped_samples = int(np.count_nonzero(clipped_mask))
    peak_amp = float(np.max(np.abs(iq))) if iq.size else 0.0
    gap_starts = tuple(recording.metadata.gap_sample_starts)
    dropped = sum(seg.dropped_samples_estimate for seg in recording.metadata.captures if seg.overflow_before_segment)
    return ReceiverHealth(
        num_samples=recording.num_samples,
        duration_s=recording.duration_s,
        finite_ok=finite_ok,
        clipping_threshold=clipping_threshold,
        clipped_samples=clipped_samples,
        clipping_rate=float(clipped_samples / max(iq.size, 1)),
        peak_amplitude=peak_amp,
        overflow_count=recording.metadata.overflow_count,
        gap_sample_starts=gap_starts,
        dropped_samples_estimate=dropped,
    )


def translate_frequency(
    iq: np.ndarray,
    sample_rate_hz: float,
    shift_hz: float,
    *,
    start_sample: int = 0,
) -> np.ndarray:
    """Multiply complex baseband samples by exp(-j 2 pi shift_hz t) to recenter shift_hz to 0 Hz."""
    samples = np.asarray(iq, dtype=np.complex64).reshape(-1)
    idx = np.arange(start_sample, start_sample + samples.size, dtype=np.float64)
    phasor = np.exp(-1j * 2.0 * np.pi * (float(shift_hz) / float(sample_rate_hz)) * idx)
    return (samples * phasor).astype(np.complex64)


def recenter_and_decimate(
    iq: np.ndarray,
    sample_rate_hz: float,
    target_offset_hz: float,
    decimation_factor: int,
    *,
    filter_taps: int = 65,
) -> tuple[np.ndarray, float]:
    """Translate target_offset_hz to baseband BEFORE low-pass filtering and decimation.

    Using a zero-phase FIR filter (`filtfilt`) preserves sample alignment so
    timing offsets do not drift by half the filter group delay.
    """
    if decimation_factor < 1:
        raise ValueError("decimation_factor must be >= 1")
    shifted = translate_frequency(iq, sample_rate_hz, target_offset_hz)
    if decimation_factor == 1:
        return shifted, float(sample_rate_hz)

    cutoff = 0.85 / float(decimation_factor)
    taps = signal.firwin(filter_taps, cutoff=cutoff, window="hann")
    filtered_i = signal.filtfilt(taps, [1.0], shifted.real.astype(np.float64))
    filtered_q = signal.filtfilt(taps, [1.0], shifted.imag.astype(np.float64))
    decimated = (filtered_i[::decimation_factor] + 1j * filtered_q[::decimation_factor]).astype(np.complex64)
    return decimated, float(sample_rate_hz) / float(decimation_factor)


def compute_spectrum_summary(
    iq: np.ndarray,
    sample_rate_hz: float,
    center_frequency_hz: float,
    *,
    fft_size: int = 512,
    hop_size: int = 256,
    window_name: str = "hann",
) -> SpectrumSummary:
    """Compute Welch PSD and STFT spectrogram with calibrated dBFS bin power."""
    samples = np.asarray(iq, dtype=np.complex64).reshape(-1)
    if samples.size < fft_size:
        raise ValueError(f"Need at least {fft_size} samples for FFT, got {samples.size}")

    win = signal.get_window(window_name, fft_size, fftbins=True)
    win_power = float(np.sum(win**2))

    # Build framed STFT manually for exact control of bin scaling and complex two-sided freqs.
    num_frames = 1 + (samples.size - fft_size) // hop_size
    frame_starts = np.arange(num_frames) * hop_size
    stft_power = np.empty((num_frames, fft_size), dtype=np.float64)
    for i, start in enumerate(frame_starts):
        seg = samples[start : start + fft_size] * win
        spec = np.fft.fftshift(np.fft.fft(seg, n=fft_size))
        # Parseval-consistent average power per bin (sum over bins = mean |x|^2).
        stft_power[i] = (np.abs(spec) ** 2) / (fft_size * win_power)

    freqs = np.fft.fftshift(np.fft.fftfreq(fft_size, d=1.0 / sample_rate_hz))
    times = (frame_starts + fft_size / 2.0) / float(sample_rate_hz)
    mean_psd_linear = np.mean(stft_power, axis=0)

    # Estimate broadband noise floor from the 20th percentile frame power (robust when bursts occupy < 70%).
    frame_total_power = np.sum(stft_power, axis=1)
    quiet_threshold = float(np.percentile(frame_total_power, 25))
    quiet_frames = frame_total_power <= max(quiet_threshold, 1e-18)
    noise_power_linear = float(np.median(frame_total_power[quiet_frames]))
    noise_floor_dbfs = float(10.0 * np.log10(max(noise_power_linear, 1e-18)))

    return SpectrumSummary(
        psd_freqs_hz=freqs,
        psd_dbfs_per_bin=10.0 * np.log10(np.maximum(mean_psd_linear, 1e-18)),
        stft_times_s=times,
        stft_freqs_hz=freqs,
        stft_power_db=10.0 * np.log10(np.maximum(stft_power, 1e-18)),
        fft_size=fft_size,
        hop_size=hop_size,
        window_name=window_name,
        noise_floor_dbfs=noise_floor_dbfs,
        sample_rate_hz=float(sample_rate_hz),
        center_frequency_hz=float(center_frequency_hz),
    )


def measure_occupied_bandwidth_99(
    iq_segment: np.ndarray,
    sample_rate_hz: float,
    noise_psd_linear_per_bin: float,
    *,
    fft_size: int = 512,
) -> tuple[float, float, float, float, str]:
    """Measure center offset, lower/upper edges, and 99% occupied bandwidth (Hz).

    Method (per handoff Section 10):
    1. Compute averaged linear Hann-windowed power spectrum over the isolated segment.
    2. Subtract the estimated noise PSD per bin (clipped at zero) to isolate excess
       signal power, falling back to unsubtracted linear power if excess energy is
       negligible.
    3. Integrate linear power across frequency and take the 0.5% and 99.5% cumulative
       power edges.
    """
    samples = np.asarray(iq_segment, dtype=np.complex64).reshape(-1)
    nfft = min(fft_size, samples.size)
    if nfft < 32:
        return 0.0, -sample_rate_hz / 2.0, sample_rate_hz / 2.0, float(sample_rate_hz), "segment_too_short"

    hop = max(nfft // 2, 1)
    win = signal.get_window("hann", nfft, fftbins=True)
    win_power = float(np.sum(win**2))
    starts = range(0, samples.size - nfft + 1, hop)
    acc = np.zeros(nfft, dtype=np.float64)
    count = 0
    for start in starts:
        seg = samples[start : start + nfft] * win
        spec = np.fft.fftshift(np.fft.fft(seg, n=nfft))
        acc += (np.abs(spec) ** 2) / (nfft * win_power)
        count += 1
    psd_linear = acc / max(count, 1)
    freqs = np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0 / sample_rate_hz))

    # Scale noise PSD per bin if nfft differs from reference fft_size.
    bin_noise = float(noise_psd_linear_per_bin) * (fft_size / float(nfft))
    # Use a mild 1.5x noise gate so far-out noise fluctuations don't stretch the 0.5%/99.5% tails.
    excess = np.where(psd_linear > 1.5 * bin_noise, np.maximum(psd_linear - bin_noise, 0.0), 0.0)
    if float(np.sum(excess)) > 1e-15:
        power_for_obw = excess
        noise_treatment = "noise_psd_subtracted_with_1.5x_floor_gate"
    else:
        power_for_obw = psd_linear
        noise_treatment = "raw_linear_power_fallback_low_snr"

    total_power = float(np.sum(power_for_obw))
    cumulative = np.cumsum(power_for_obw) / max(total_power, 1e-18)
    low_idx = int(np.searchsorted(cumulative, 0.005))
    high_idx = int(np.searchsorted(cumulative, 0.995))
    low_idx = min(max(low_idx, 0), nfft - 1)
    high_idx = min(max(high_idx, low_idx), nfft - 1)

    df = float(sample_rate_hz) / float(nfft)
    lower_edge = float(freqs[low_idx] - 0.5 * df)
    upper_edge = float(freqs[high_idx] + 0.5 * df)
    obw_99 = float(max(upper_edge - lower_edge, df))
    center_offset = float(np.sum(freqs * power_for_obw) / max(total_power, 1e-18))
    return center_offset, lower_edge, upper_edge, obw_99, noise_treatment


def segment_active_events(
    recording: SigMFRecording,
    spectrum: SpectrumSummary,
    *,
    snr_threshold_db: float = 4.5,
    min_duration_samples: int = 256,
    merge_gap_samples: int = 128,
    clipping_threshold: float = 0.98,
) -> list[DetectedSegment]:
    """Segment active RF bursts from the recording using frame energy above the noise floor."""
    iq = recording.samples
    fs = recording.metadata.sample_rate_hz
    fc = recording.metadata.center_frequency_hz
    fft_size = spectrum.fft_size
    hop_size = spectrum.hop_size

    frame_linear = np.sum(10.0 ** (spectrum.stft_power_db / 10.0), axis=1)
    noise_linear = 10.0 ** (spectrum.noise_floor_dbfs / 10.0)
    noise_psd_per_bin = noise_linear / float(fft_size)
    threshold_linear = noise_linear * (10.0 ** (snr_threshold_db / 10.0))

    active_frames = frame_linear > threshold_linear
    if not np.any(active_frames):
        return []

    # Group contiguous active frame indices.
    raw_spans: list[tuple[int, int]] = []
    in_run = False
    run_start = 0
    for idx, is_active in enumerate(active_frames):
        if is_active and not in_run:
            run_start = idx
            in_run = True
        elif not is_active and in_run:
            raw_spans.append((run_start, idx - 1))
            in_run = False
    if in_run:
        raw_spans.append((run_start, len(active_frames) - 1))

    # Convert frame spans to sample spans and merge tiny gaps (but never across a known overflow gap).
    gap_starts = recording.metadata.gap_sample_starts
    sample_spans: list[tuple[int, int]] = []
    for f_start, f_end in raw_spans:
        s_start = f_start * hop_size
        s_end = min(iq.size, f_end * hop_size + fft_size)
        if sample_spans:
            prev_start, prev_end = sample_spans[-1]
            crosses_gap = any(prev_end <= g <= s_start for g in gap_starts)
            if (s_start - prev_end) <= merge_gap_samples and not crosses_gap:
                sample_spans[-1] = (prev_start, s_end)
                continue
        sample_spans.append((s_start, s_end))

    events: list[DetectedSegment] = []
    event_counter = 0
    for s_start, s_end in sample_spans:
        if (s_end - s_start) < min_duration_samples:
            continue
        seg = iq[s_start:s_end]
        # Refine start/end to exact sample envelope where instantaneous power exceeds 2x noise.
        inst_power = np.abs(seg) ** 2
        kernel = np.ones(min(32, seg.size), dtype=np.float64) / float(min(32, seg.size))
        smooth_power = np.convolve(inst_power, kernel, mode="same")
        above = np.flatnonzero(smooth_power > 2.0 * noise_linear)
        if above.size >= min_duration_samples // 2:
            refined_start = s_start + int(above[0])
            refined_end = s_start + int(above[-1]) + 1
            seg = iq[refined_start:refined_end]
            s_start, s_end = refined_start, refined_end

        mean_power = float(np.mean(np.abs(seg) ** 2))
        signal_only = max(mean_power - noise_linear, 1e-18)
        snr_db = float(10.0 * np.log10(signal_only / max(noise_linear, 1e-18)))
        rel_power_dbfs = float(10.0 * np.log10(max(mean_power, 1e-18)))

        center_off, low_off, high_off, obw_99, noise_treatment = measure_occupied_bandwidth_99(
            seg, fs, noise_psd_per_bin, fft_size=fft_size
        )

        clipped_mask = (np.abs(seg.real) >= clipping_threshold) | (np.abs(seg.imag) >= clipping_threshold)
        clipped_fraction = float(np.mean(clipped_mask))
        gap_affected = any(s_start < g < s_end for g in gap_starts)
        truncated_edge = (s_start <= 8) or (s_end >= iq.size - 8)

        flags: list[str] = []
        if clipped_fraction > 0.005:
            flags.append("clipped")
        if gap_affected:
            flags.append("overflow_gap_inside_event")
        if truncated_edge:
            flags.append("truncated_at_recording_boundary")
        if snr_db < 3.0:
            flags.append("low_snr")
        if not flags:
            flags.append("ok")

        event_counter += 1
        events.append(
            DetectedSegment(
                event_id=f"EVT-{event_counter:03d}",
                start_sample=int(s_start),
                end_sample=int(s_end),
                start_time_s=float(s_start / fs),
                duration_s=float((s_end - s_start) / fs),
                center_offset_hz=center_off,
                center_frequency_hz=float(fc + center_off),
                lower_edge_hz=float(fc + low_off),
                upper_edge_hz=float(fc + high_off),
                occupied_bw_99_hz=obw_99,
                noise_treatment=noise_treatment,
                relative_power_dbfs=rel_power_dbfs,
                noise_floor_dbfs=spectrum.noise_floor_dbfs,
                estimated_snr_db=snr_db,
                peak_amplitude=float(np.max(np.abs(seg))),
                clipped_fraction=clipped_fraction,
                gap_affected=gap_affected,
                truncated_edge=truncated_edge,
                validity_flags=tuple(flags),
            )
        )
    return events


def receiver_health_to_dict(health: ReceiverHealth) -> dict[str, Any]:
    return {
        "num_samples": health.num_samples,
        "duration_s": round(health.duration_s, 6),
        "finite_ok": health.finite_ok,
        "clipping_threshold": health.clipping_threshold,
        "clipped_samples": health.clipped_samples,
        "clipping_rate": round(health.clipping_rate, 6),
        "peak_amplitude": round(health.peak_amplitude, 4),
        "overflow_count": health.overflow_count,
        "gap_sample_starts": list(health.gap_sample_starts),
        "dropped_samples_estimate": health.dropped_samples_estimate,
    }
