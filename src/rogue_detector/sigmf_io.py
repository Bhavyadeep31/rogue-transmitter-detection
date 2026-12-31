"""SigMF-compatible I/Q capture reader/writer with discontinuity and provenance tracking.

Supports complex float32 (`cf32_le`) and interleaved signed int16 (`ci16_le`)
recordings using the same buffered capture metadata contract expected from a
future USRP B210 / GNU Radio receive-only chain.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


SIGMF_VERSION = "1.2.0"
SUPPORTED_DATATYPES = {
    "cf32_le": (np.dtype("<f4"), 2, 1.0),
    "ci16_le": (np.dtype("<i2"), 2, 32768.0),
}


@dataclass(frozen=True)
class CaptureSegment:
    """One contiguous capture segment in a SigMF recording."""

    sample_start: int
    frequency_hz: float
    datetime_utc: str | None = None
    overflow_before_segment: bool = False
    dropped_samples_estimate: int = 0
    note: str = ""


@dataclass(frozen=True)
class SigMFMetadata:
    """Normalized metadata contract for a passive SDR or simulated SigMF recording."""

    datatype: str
    sample_rate_hz: float
    center_frequency_hz: float
    capture_id: str
    simulated: bool
    gain_mode: str = "fixed"
    gain_db: float | None = None
    hardware: str = "simulated-baseband"
    author: str = "rogue-detector-pilot"
    description: str = ""
    datetime_utc: str = ""
    sha512: str = ""
    captures: tuple[CaptureSegment, ...] = ()
    annotations: tuple[dict[str, Any], ...] = ()
    extra_global: dict[str, Any] = field(default_factory=dict)

    @property
    def overflow_count(self) -> int:
        return sum(1 for seg in self.captures if seg.overflow_before_segment)

    @property
    def gap_sample_starts(self) -> list[int]:
        return [seg.sample_start for seg in self.captures if seg.overflow_before_segment]


@dataclass(frozen=True)
class SigMFRecording:
    """Loaded complex64 baseband samples paired with validated SigMF metadata."""

    samples: np.ndarray
    metadata: SigMFMetadata
    data_path: Path
    meta_path: Path

    @property
    def num_samples(self) -> int:
        return int(self.samples.size)

    @property
    def duration_s(self) -> float:
        return float(self.samples.size) / float(self.metadata.sample_rate_hz)


def _sha512_file(path: Path, chunk_bytes: int = 1024 * 1024) -> str:
    digest = hashlib.sha512()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def write_sigmf(
    base_path: str | Path,
    samples: np.ndarray,
    *,
    sample_rate_hz: float,
    center_frequency_hz: float,
    capture_id: str,
    simulated: bool,
    datatype: str = "cf32_le",
    gain_mode: str = "fixed",
    gain_db: float | None = None,
    hardware: str = "simulated-baseband",
    description: str = "",
    datetime_utc: str = "2026-12-31T00:00:00Z",
    captures: list[CaptureSegment] | None = None,
    annotations: list[dict[str, Any]] | None = None,
    extra_global: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write a `.sigmf-data` and `.sigmf-meta` pair with SHA-512 integrity hash."""
    if datatype not in SUPPORTED_DATATYPES:
        raise ValueError(f"Unsupported SigMF datatype {datatype!r}; expected one of {sorted(SUPPORTED_DATATYPES)}")
    if sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be positive")

    iq = np.asarray(samples, dtype=np.complex64).reshape(-1)
    if not np.isfinite(iq).all():
        raise ValueError("Cannot write non-finite I/Q samples to SigMF")

    stem = Path(base_path)
    if stem.suffix in (".sigmf-data", ".sigmf-meta"):
        stem = stem.with_suffix("")
    stem.parent.mkdir(parents=True, exist_ok=True)
    data_path = stem.with_suffix(".sigmf-data")
    meta_path = stem.with_suffix(".sigmf-meta")

    if datatype == "cf32_le":
        interleaved = np.empty(iq.size * 2, dtype="<f4")
        interleaved[0::2] = iq.real
        interleaved[1::2] = iq.imag
        interleaved.tofile(data_path)
    else:
        scaled_i = np.clip(np.round(iq.real * 32767.0), -32768, 32767).astype("<i2")
        scaled_q = np.clip(np.round(iq.imag * 32767.0), -32768, 32767).astype("<i2")
        interleaved = np.empty(iq.size * 2, dtype="<i2")
        interleaved[0::2] = scaled_i
        interleaved[1::2] = scaled_q
        interleaved.tofile(data_path)

    file_hash = _sha512_file(data_path)
    segments = captures or [
        CaptureSegment(
            sample_start=0,
            frequency_hz=center_frequency_hz,
            datetime_utc=datetime_utc,
            overflow_before_segment=False,
        )
    ]

    global_section: dict[str, Any] = {
        "core:datatype": datatype,
        "core:sample_rate": float(sample_rate_hz),
        "core:version": SIGMF_VERSION,
        "core:hw": hardware,
        "core:author": "rogue-detector-pilot",
        "core:description": description,
        "core:sha512": file_hash,
        "rogue_detector:capture_id": capture_id,
        "rogue_detector:simulated": bool(simulated),
        "rogue_detector:gain_mode": gain_mode,
        "rogue_detector:gain_db": gain_db,
        "rogue_detector:datetime_utc": datetime_utc,
        "rogue_detector:amplitude_scale": "relative_full_scale_dbfs",
    }
    if extra_global:
        global_section.update(extra_global)

    captures_section: list[dict[str, Any]] = []
    for seg in segments:
        entry: dict[str, Any] = {
            "core:sample_start": int(seg.sample_start),
            "core:frequency": float(seg.frequency_hz),
        }
        if seg.datetime_utc:
            entry["core:datetime"] = seg.datetime_utc
        if seg.overflow_before_segment:
            entry["rogue_detector:overflow_before_segment"] = True
            entry["rogue_detector:dropped_samples_estimate"] = int(seg.dropped_samples_estimate)
        if seg.note:
            entry["rogue_detector:note"] = seg.note
        captures_section.append(entry)

    payload = {
        "global": global_section,
        "captures": captures_section,
        "annotations": annotations or [],
    }
    meta_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return data_path, meta_path


def read_sigmf(base_path: str | Path, *, verify_hash: bool = True) -> SigMFRecording:
    """Read and validate a `.sigmf-data` / `.sigmf-meta` pair into complex64 samples."""
    path = Path(base_path)
    if path.suffix in (".sigmf-data", ".sigmf-meta"):
        stem = path.with_suffix("")
    else:
        stem = path
    data_path = stem.with_suffix(".sigmf-data")
    meta_path = stem.with_suffix(".sigmf-meta")

    if not data_path.exists():
        raise FileNotFoundError(f"Missing SigMF data file: {data_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing SigMF metadata file: {meta_path}")

    raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    global_meta = raw_meta.get("global", {})
    datatype = str(global_meta.get("core:datatype", ""))
    if datatype not in SUPPORTED_DATATYPES:
        raise ValueError(f"Unsupported core:datatype {datatype!r} in {meta_path}")

    expected_hash = str(global_meta.get("core:sha512", ""))
    actual_hash = _sha512_file(data_path)
    if verify_hash and expected_hash and expected_hash != actual_hash:
        raise ValueError(f"SHA-512 mismatch for {data_path}: expected {expected_hash[:16]}..., got {actual_hash[:16]}...")

    dtype, components, scale = SUPPORTED_DATATYPES[datatype]
    raw_values = np.fromfile(data_path, dtype=dtype)
    if raw_values.size % components != 0:
        raise ValueError(f"Odd scalar count ({raw_values.size}) in complex SigMF file {data_path}")
    pairs = raw_values.reshape(-1, 2).astype(np.float32) / np.float32(scale)
    samples = (pairs[:, 0] + 1j * pairs[:, 1]).astype(np.complex64)

    raw_captures = raw_meta.get("captures", [])
    segments: list[CaptureSegment] = []
    for entry in raw_captures:
        segments.append(
            CaptureSegment(
                sample_start=int(entry.get("core:sample_start", 0)),
                frequency_hz=float(entry.get("core:frequency", 0.0)),
                datetime_utc=entry.get("core:datetime"),
                overflow_before_segment=bool(entry.get("rogue_detector:overflow_before_segment", False)),
                dropped_samples_estimate=int(entry.get("rogue_detector:dropped_samples_estimate", 0)),
                note=str(entry.get("rogue_detector:note", "")),
            )
        )
    center_freq = segments[0].frequency_hz if segments else float(global_meta.get("core:frequency", 0.0))

    metadata = SigMFMetadata(
        datatype=datatype,
        sample_rate_hz=float(global_meta["core:sample_rate"]),
        center_frequency_hz=center_freq,
        capture_id=str(global_meta.get("rogue_detector:capture_id", stem.name)),
        simulated=bool(global_meta.get("rogue_detector:simulated", False)),
        gain_mode=str(global_meta.get("rogue_detector:gain_mode", "unknown")),
        gain_db=global_meta.get("rogue_detector:gain_db"),
        hardware=str(global_meta.get("core:hw", "unknown")),
        author=str(global_meta.get("core:author", "")),
        description=str(global_meta.get("core:description", "")),
        datetime_utc=str(global_meta.get("rogue_detector:datetime_utc", segments[0].datetime_utc if segments else "")),
        sha512=actual_hash,
        captures=tuple(segments),
        annotations=tuple(raw_meta.get("annotations", [])),
        extra_global={
            k: v
            for k, v in global_meta.items()
            if k
            not in {
                "core:datatype",
                "core:sample_rate",
                "core:version",
                "core:hw",
                "core:author",
                "core:description",
                "core:sha512",
                "rogue_detector:capture_id",
                "rogue_detector:simulated",
                "rogue_detector:gain_mode",
                "rogue_detector:gain_db",
                "rogue_detector:datetime_utc",
            }
        },
    )
    return SigMFRecording(samples=samples, metadata=metadata, data_path=data_path, meta_path=meta_path)
