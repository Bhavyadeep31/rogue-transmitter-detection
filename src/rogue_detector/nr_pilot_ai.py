"""Experiment NR-01 (NR sync burst detection) and AMC-01 (isolated modulation baseline).

Implements the exact comparative evaluation prescribed in ANTIGRAVITY_HANDOFF.md Section 11:
- Window length (2,560 samples at 15.36 MS/s = 166.7 us) holds a full 4-symbol
  30 kHz NR SSB burst (~142.7 us) plus timing margin.
- Three supervised classes: `noise`, `non_nr_ofdm` (hard bandwidth/power-matched
  negative control), and `nr_sync`.
- Session/transmitter-disjoint train/validation/test splits created BEFORE augmentation.
- Fair 3-way comparison on identical held-out windows:
    1. Energy/PSD baseline (Linear/RF on mean power + coarse PSD)
    2. 3GPP TS 38.211 PSS/SSS DSP verifier
    3. Compact Residual 1D CNN (2-channel RMS-normalized I/Q) with abstention threshold
- Controls:
    - Metadata-only / constant-waveform ablation (verifies AI responds to actual I/Q)
    - Out-of-distribution stress check (unseen lower SNR, higher CFO, and unfamiliar QPSK bursts)
- Separate AMC-01 isolated single-carrier classifier (`BPSK`, `QPSK`, `8PSK`) that
  explicitly abstains (`mixed_or_unresolved`) on multi-modulation/OFDM or low-confidence windows.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from rogue_detector.dsp import translate_frequency
from rogue_detector.features import extract_features
from rogue_detector.nr_sync import (
    synthesize_non_nr_ofdm_burst,
    synthesize_nr_ssb_burst,
    verify_nr_sync_window,
)


NR01_CLASSES = ("noise", "non_nr_ofdm", "nr_sync")
AMC01_CLASSES = ("BPSK", "QPSK", "8PSK")
NR01_WINDOW_SAMPLES = 2560  # 166.67 us at 15.36 MS/s (> 142.71 us 4-symbol 30 kHz SSB)
NR01_SAMPLE_RATE_HZ = 15_360_000.0


class _ResBlock1D(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 5) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=pad, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels, channels, kernel_size, padding=pad, bias=False),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class CompactNR1DCNN(nn.Module):
    """Compact multi-scale 1D Residual CNN over 2-channel RMS-normalized baseband I/Q."""

    def __init__(self, num_classes: int = 3) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(2, 24, kernel_size=15, stride=4, padding=7, bias=False),
            nn.BatchNorm1d(24),
            nn.ReLU(inplace=True),
            nn.Conv1d(24, 40, kernel_size=9, stride=4, padding=4, bias=False),
            nn.BatchNorm1d(40),
            nn.ReLU(inplace=True),
            _ResBlock1D(40, kernel_size=7),
            nn.Conv1d(40, 56, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(56),
            nn.ReLU(inplace=True),
            _ResBlock1D(56, kernel_size=5),
        )
        self.head = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(56 * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(x)
        pooled = torch.cat((feat.mean(dim=-1), feat.amax(dim=-1)), dim=-1)
        return self.head(pooled)


def normalize_iq_windows(iq: np.ndarray) -> np.ndarray:
    """Convert complex64 (N, L) -> float32 (N, 2, L) normalized by per-window shared I/Q RMS."""
    x = np.stack((iq.real, iq.imag), axis=1).astype(np.float32)
    rms = np.sqrt(np.mean(np.sum(x * x, axis=1), axis=1, keepdims=True))
    return x / np.maximum(rms[:, None, :], 1e-8)


def _apply_channel_impairments(
    burst: np.ndarray,
    rng: np.random.Generator,
    *,
    window_len: int,
    sample_rate_hz: float,
    snr_db: float,
    cfo_hz: float,
    multipath: bool = True,
) -> np.ndarray:
    """Embed a burst inside a fixed-length window with timing shift, CFO, mild fading, and AWGN."""
    max_start = max(window_len - burst.size, 0)
    start = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0

    sig = burst.copy()
    if multipath:
        # Mild 2-tap multipath (random complex secondary path at 1-4 sample delay).
        delay = int(rng.integers(1, 5))
        tap2 = rng.uniform(0.05, 0.25) * np.exp(1j * rng.uniform(-np.pi, np.pi))
        faded = sig.copy()
        faded[delay:] += (tap2 * sig[:-delay]).astype(np.complex64)
        sig = faded

    phase = float(rng.uniform(-np.pi, np.pi))
    sig = (sig * np.exp(1j * phase)).astype(np.complex64)
    if abs(cfo_hz) > 1e-6:
        sig = translate_frequency(sig, sample_rate_hz, -cfo_hz)

    # Normalize signal power on burst span, scale to random amplitude, add AWGN across full window.
    sig_rms = float(np.sqrt(np.mean(np.abs(sig) ** 2)))
    sig = (sig / max(sig_rms, 1e-12)).astype(np.complex64)
    amp = float(rng.uniform(0.15, 0.65))
    noise_rms = amp * (10.0 ** (-snr_db / 20.0))

    noise = (
        rng.normal(0.0, noise_rms / np.sqrt(2.0), window_len)
        + 1j * rng.normal(0.0, noise_rms / np.sqrt(2.0), window_len)
    ).astype(np.complex64)
    end = min(start + sig.size, window_len)
    noise[start:end] += (amp * sig[: end - start]).astype(np.complex64)
    return noise


def generate_nr01_split_dataset(
    *,
    sessions_per_class: int = 12,
    windows_per_session: int = 24,
    seed: int = 7,
    snr_range_db: tuple[float, float] = (-2.0, 20.0),
    cfo_max_hz: float = 5_000.0,
) -> dict[str, Any]:
    """Generate session-grouped virtual NR-01 data (train/val/test split by session ID)."""
    rng = np.random.default_rng(seed)
    all_iq: list[np.ndarray] = []
    all_y: list[int] = []
    all_snr: list[float] = []
    all_split: list[str] = []
    all_session: list[str] = []

    # Partition sessions 8 / 2 / 2 -> 66.7% train, 16.7% val, 16.7% test (strictly disjoint PCIs & sessions).
    n_train = max(1, int(round(sessions_per_class * 2 / 3)))
    n_val = max(1, (sessions_per_class - n_train) // 2)

    pci_pool = rng.permutation(1008)
    pci_cursor = 0

    for class_idx, class_name in enumerate(NR01_CLASSES):
        for s_idx in range(sessions_per_class):
            if s_idx < n_train:
                split_name = "train"
            elif s_idx < n_train + n_val:
                split_name = "val"
            else:
                split_name = "test"
            session_id = f"{class_name}_sess_{s_idx:02d}"
            # Assign a distinct PCI to each nr_sync session so test PCIs are never seen during training.
            session_pci = int(pci_pool[pci_cursor % 1008])
            pci_cursor += 1

            for _ in range(windows_per_session):
                snr_db = float(rng.uniform(snr_range_db[0], snr_range_db[1]))
                cfo_hz = float(rng.uniform(-cfo_max_hz, cfo_max_hz))
                if class_name == "noise":
                    noise_rms = float(10.0 ** (rng.uniform(-38.0, -18.0) / 20.0))
                    win = (
                        rng.normal(0.0, noise_rms / np.sqrt(2.0), NR01_WINDOW_SAMPLES)
                        + 1j * rng.normal(0.0, noise_rms / np.sqrt(2.0), NR01_WINDOW_SAMPLES)
                    ).astype(np.complex64)
                    snr_db = -99.0
                elif class_name == "non_nr_ofdm":
                    burst = synthesize_non_nr_ofdm_burst(NR01_SAMPLE_RATE_HZ, num_symbols=4, rng=rng)
                    win = _apply_channel_impairments(
                        burst,
                        rng,
                        window_len=NR01_WINDOW_SAMPLES,
                        sample_rate_hz=NR01_SAMPLE_RATE_HZ,
                        snr_db=snr_db,
                        cfo_hz=cfo_hz,
                        multipath=True,
                    )
                else:
                    burst = synthesize_nr_ssb_burst(session_pci, sample_rate_hz=NR01_SAMPLE_RATE_HZ, rng=rng)
                    win = _apply_channel_impairments(
                        burst,
                        rng,
                        window_len=NR01_WINDOW_SAMPLES,
                        sample_rate_hz=NR01_SAMPLE_RATE_HZ,
                        snr_db=snr_db,
                        cfo_hz=cfo_hz,
                        multipath=True,
                    )
                all_iq.append(win)
                all_y.append(class_idx)
                all_snr.append(snr_db)
                all_split.append(split_name)
                all_session.append(session_id)

    return {
        "iq": np.stack(all_iq, axis=0),
        "y": np.asarray(all_y, dtype=np.int64),
        "snr_db": np.asarray(all_snr, dtype=np.float32),
        "split": np.asarray(all_split),
        "session_id": np.asarray(all_session),
        "class_names": list(NR01_CLASSES),
    }


def _energy_psd_features(iq_windows: np.ndarray) -> np.ndarray:
    """Simple energy + 16-bin normalized PSD feature baseline (no sequence/phase knowledge)."""
    feats: list[np.ndarray] = []
    for win in iq_windows:
        norm = win / max(float(np.sqrt(np.mean(np.abs(win) ** 2))), 1e-8)
        power = np.abs(np.fft.fftshift(np.fft.fft(norm * np.hanning(norm.size)))) ** 2
        bins = np.array([chunk.mean() for chunk in np.array_split(power, 16)], dtype=np.float64)
        bins_db = 10.0 * np.log10(bins + 1e-12)
        env = np.abs(norm)
        peak_to_rms = float(np.max(env))
        env_std = float(np.std(env))
        feats.append(np.concatenate(([peak_to_rms, env_std], bins_db)))
    return np.vstack(feats)


def _predict_cnn_with_abstention(
    model: CompactNR1DCNN,
    iq_windows: np.ndarray,
    *,
    confidence_threshold: float = 0.65,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return raw predictions, top confidence scores, and abstention mask."""
    x = normalize_iq_windows(iq_windows)
    model.eval()
    probs_list: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch = torch.from_numpy(x[start : start + batch_size])
            logits = model(batch)
            probs_list.append(torch.softmax(logits, dim=-1).numpy())
    probs = np.concatenate(probs_list, axis=0)
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    abstain = conf < confidence_threshold
    return pred, conf, abstain


def run_nr01_pilot_experiment(
    model_path: str | Path,
    *,
    seed: int = 7,
    epochs: int = 12,
    sessions_per_class: int = 12,
    windows_per_session: int = 24,
) -> tuple[CompactNR1DCNN, dict[str, Any]]:
    """Train and fairly benchmark NR-01 (Energy/PSD vs PSS/SSS Verifier vs Compact 1D CNN)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))

    t0_all = time.perf_counter()
    data = generate_nr01_split_dataset(
        sessions_per_class=sessions_per_class,
        windows_per_session=windows_per_session,
        seed=seed,
    )
    iq = data["iq"]
    y = data["y"]
    split = data["split"]

    train_mask = split == "train"
    val_mask = split == "val"
    test_mask = split == "test"

    x_train_raw, y_train = iq[train_mask], y[train_mask]
    x_val_raw, y_val = iq[val_mask], y[val_mask]
    x_test_raw, y_test = iq[test_mask], y[test_mask]

    # --- 1. Energy/PSD baseline ---
    t_b0 = time.perf_counter()
    f_train = _energy_psd_features(x_train_raw)
    f_test = _energy_psd_features(x_test_raw)
    rf = RandomForestClassifier(n_estimators=120, random_state=seed, n_jobs=-1)
    rf.fit(f_train, y_train)
    rf_pred = rf.predict(f_test)
    rf_ms_per_win = (time.perf_counter() - t_b0) * 1000.0 / max(len(x_test_raw), 1)
    rf_nr_recall = float(np.mean(rf_pred[y_test == 2] == 2))
    rf_ofdm_fa = float(np.mean(rf_pred[y_test == 1] == 2))
    rf_noise_fa = float(np.mean(rf_pred[y_test == 0] == 2))

    # --- 2. 3GPP PSS/SSS DSP Verifier on identical test windows ---
    t_v0 = time.perf_counter()
    verifier_pred_nr = np.zeros(len(x_test_raw), dtype=np.int64)
    for i, win in enumerate(x_test_raw):
        res = verify_nr_sync_window(
            win,
            NR01_SAMPLE_RATE_HZ,
            cfo_grid_hz=(0.0, -3000.0, 3000.0, -5000.0, 5000.0),
        )
        if res.detected:
            verifier_pred_nr[i] = 1
    verifier_ms_per_win = (time.perf_counter() - t_v0) * 1000.0 / max(len(x_test_raw), 1)
    ver_nr_recall = float(np.mean(verifier_pred_nr[y_test == 2] == 1))
    ver_ofdm_fa = float(np.mean(verifier_pred_nr[y_test == 1] == 1))
    ver_noise_fa = float(np.mean(verifier_pred_nr[y_test == 0] == 1))

    # --- 3. Compact Residual 1D CNN ---
    x_train = normalize_iq_windows(x_train_raw)
    x_val = normalize_iq_windows(x_val_raw)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=64,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_val), torch.from_numpy(y_val)),
        batch_size=64,
        shuffle=False,
    )

    model = CompactNR1DCNN(num_classes=len(NR01_CLASSES))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-4)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.02)

    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    history: list[dict[str, float]] = []

    t_train0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss, tr_correct, tr_seen = 0.0, 0, 0
        for bx, by in train_loader:
            # Training-only random common phase rotation & mild timing roll (receiver offset augmentation).
            phase = torch.rand(bx.size(0)) * (2.0 * torch.pi)
            c, s = phase.cos()[:, None], phase.sin()[:, None]
            i_p, q_p = bx[:, 0, :].clone(), bx[:, 1, :].clone()
            bx = torch.stack((i_p * c - q_p * s, i_p * s + q_p * c), dim=1)

            optimizer.zero_grad(set_to_none=True)
            logits = model(bx)
            loss = loss_fn(logits, by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=4.0)
            optimizer.step()
            tr_loss += float(loss.item()) * by.size(0)
            tr_correct += int((logits.argmax(1) == by).sum().item())
            tr_seen += by.size(0)

        model.eval()
        v_losses: list[float] = []
        v_correct, v_seen = 0, 0
        with torch.no_grad():
            for bx, by in val_loader:
                logits = model(bx)
                v_losses.append(float(loss_fn(logits, by).item()))
                v_correct += int((logits.argmax(1) == by).sum().item())
                v_seen += by.size(0)
        v_loss = float(np.mean(v_losses))
        v_acc = v_correct / max(v_seen, 1)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_loss / max(tr_seen, 1), 4),
                "train_acc": round(tr_correct / max(tr_seen, 1), 4),
                "val_loss": round(v_loss, 4),
                "val_acc": round(v_acc, 4),
            }
        )
        if v_loss < best_val_loss:
            best_val_loss = v_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_wall_s = time.perf_counter() - t_train0
    assert best_state is not None
    model.load_state_dict(best_state)

    # Evaluate CNN on held-out test split with explicit abstention threshold.
    confidence_threshold = 0.65
    t_inf0 = time.perf_counter()
    cnn_pred, cnn_conf, cnn_abstain = _predict_cnn_with_abstention(
        model, x_test_raw, confidence_threshold=confidence_threshold
    )
    cnn_ms_per_win = (time.perf_counter() - t_inf0) * 1000.0 / max(len(x_test_raw), 1)

    cnn_nr_detected = (cnn_pred == 2) & (~cnn_abstain)
    cnn_nr_recall = float(np.mean(cnn_nr_detected[y_test == 2]))
    cnn_ofdm_fa = float(np.mean(cnn_nr_detected[y_test == 1]))
    cnn_noise_fa = float(np.mean(cnn_nr_detected[y_test == 0]))
    cnn_acc = float(np.mean(cnn_pred == y_test))
    cnn_macro_f1 = float(f1_score(y_test, cnn_pred, average="macro", zero_division=0))

    # --- 4. Metadata-only / waveform-swap control ---
    # Replace true NR test windows with RMS-matched pure noise (keeping all metadata identical).
    ctrl_rng = np.random.default_rng(seed + 99)
    nr_test_windows = x_test_raw[y_test == 2]
    fake_noise = np.empty_like(nr_test_windows)
    for i, win in enumerate(nr_test_windows):
        rms = float(np.sqrt(np.mean(np.abs(win) ** 2)))
        fake_noise[i] = (
            ctrl_rng.normal(0.0, rms / np.sqrt(2.0), win.size)
            + 1j * ctrl_rng.normal(0.0, rms / np.sqrt(2.0), win.size)
        ).astype(np.complex64)
    ctrl_pred, _, ctrl_abstain = _predict_cnn_with_abstention(
        model, fake_noise, confidence_threshold=confidence_threshold
    )
    ctrl_nr_rate = float(np.mean((ctrl_pred == 2) & (~ctrl_abstain)))

    # --- 5. Out-of-distribution stress check (unseen low SNR + large CFO + unfamiliar QPSK) ---
    ood_rng = np.random.default_rng(seed + 202)
    ood_nr = np.stack(
        [
            _apply_channel_impairments(
                synthesize_nr_ssb_burst(int(ood_rng.integers(0, 1008)), NR01_SAMPLE_RATE_HZ, rng=ood_rng),
                ood_rng,
                window_len=NR01_WINDOW_SAMPLES,
                sample_rate_hz=NR01_SAMPLE_RATE_HZ,
                snr_db=float(ood_rng.uniform(-6.0, 0.0)),
                cfo_hz=float(ood_rng.uniform(-12_000.0, 12_000.0)),
                multipath=True,
            )
            for _ in range(48)
        ],
        axis=0,
    )
    ood_nr_pred, _, ood_nr_abs = _predict_cnn_with_abstention(
        model, ood_nr, confidence_threshold=confidence_threshold
    )

    # Unfamiliar waveform: isolated QPSK burst (not in any of the 3 training classes).
    qpsk_alphabet = np.exp(1j * (np.pi / 4.0 + np.arange(4) * (np.pi / 2.0)))
    ood_qpsk_list: list[np.ndarray] = []
    for _ in range(48):
        syms = ood_rng.choice(qpsk_alphabet, size=NR01_WINDOW_SAMPLES // 16)
        up = np.repeat(syms, 16)
        ood_qpsk_list.append(
            _apply_channel_impairments(
                up.astype(np.complex64),
                ood_rng,
                window_len=NR01_WINDOW_SAMPLES,
                sample_rate_hz=NR01_SAMPLE_RATE_HZ,
                snr_db=float(ood_rng.uniform(4.0, 18.0)),
                cfo_hz=float(ood_rng.uniform(-5_000.0, 5_000.0)),
                multipath=False,
            )
        )
    ood_qpsk = np.stack(ood_qpsk_list, axis=0)
    ood_qpsk_pred, _, ood_qpsk_abs = _predict_cnn_with_abstention(
        model, ood_qpsk, confidence_threshold=confidence_threshold
    )

    destination = Path(model_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "class_names": list(NR01_CLASSES),
            "window_samples": NR01_WINDOW_SAMPLES,
            "sample_rate_hz": NR01_SAMPLE_RATE_HZ,
            "confidence_threshold": confidence_threshold,
            "model_id": "nr01-compact-1d-cnn-v1",
            "simulated_training_only": True,
            "seed": seed,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
        },
        destination,
    )

    report: dict[str, Any] = {
        "experiment_id": "NR-01-pilot-v1",
        "simulated_data_only": True,
        "window_samples": NR01_WINDOW_SAMPLES,
        "window_duration_us": round(NR01_WINDOW_SAMPLES / NR01_SAMPLE_RATE_HZ * 1e6, 2),
        "sample_rate_hz": NR01_SAMPLE_RATE_HZ,
        "class_names": list(NR01_CLASSES),
        "split_policy": "session_and_pci_disjoint_before_augmentation",
        "split_counts": {
            "train": int(np.sum(train_mask)),
            "val": int(np.sum(val_mask)),
            "test": int(np.sum(test_mask)),
        },
        "confidence_threshold": confidence_threshold,
        "training_wall_s": round(train_wall_s, 2),
        "total_wall_s": round(time.perf_counter() - t0_all, 2),
        "best_epoch": best_epoch,
        "history": history,
        "comparison_on_identical_test_split": {
            "energy_psd_baseline": {
                "overall_accuracy": round(float(np.mean(rf_pred == y_test)), 4),
                "macro_f1": round(float(f1_score(y_test, rf_pred, average="macro", zero_division=0)), 4),
                "nr_sync_recall": round(rf_nr_recall, 4),
                "non_nr_ofdm_false_nr_rate": round(rf_ofdm_fa, 4),
                "noise_false_nr_rate": round(rf_noise_fa, 4),
                "confusion_matrix": confusion_matrix(y_test, rf_pred, labels=[0, 1, 2]).tolist(),
                "latency_ms_per_window": round(rf_ms_per_win, 3),
            },
            "gpp_pss_sss_verifier": {
                "nr_sync_recall": round(ver_nr_recall, 4),
                "non_nr_ofdm_false_nr_rate": round(ver_ofdm_fa, 4),
                "noise_false_nr_rate": round(ver_noise_fa, 4),
                "latency_ms_per_window": round(verifier_ms_per_win, 3),
                "note": "Binary NR-sync verifier (searches all 1,008 PCIs; does not separate noise vs non_nr_ofdm).",
            },
            "compact_1d_cnn": {
                "overall_accuracy": round(cnn_acc, 4),
                "macro_f1": round(cnn_macro_f1, 4),
                "nr_sync_recall_after_abstention": round(cnn_nr_recall, 4),
                "non_nr_ofdm_false_nr_rate": round(cnn_ofdm_fa, 4),
                "noise_false_nr_rate": round(cnn_noise_fa, 4),
                "abstention_rate_test": round(float(np.mean(cnn_abstain)), 4),
                "confusion_matrix_raw": confusion_matrix(y_test, cnn_pred, labels=[0, 1, 2]).tolist(),
                "classification_report": classification_report(
                    y_test, cnn_pred, labels=[0, 1, 2], target_names=list(NR01_CLASSES), output_dict=True, zero_division=0
                ),
                "latency_ms_per_window": round(cnn_ms_per_win, 3),
            },
        },
        "controls": {
            "waveform_swap_metadata_control": {
                "description": "True NR test windows replaced with RMS-matched pure noise.",
                "false_nr_rate": round(ctrl_nr_rate, 4),
                "passed": ctrl_nr_rate < 0.05,
            },
            "ood_low_snr_high_cfo_nr": {
                "description": "Unseen NR sync windows at SNR [-6, 0] dB and CFO up to +/-12 kHz.",
                "nr_sync_recall": round(float(np.mean((ood_nr_pred == 2) & (~ood_nr_abs))), 4),
                "abstention_rate": round(float(np.mean(ood_nr_abs)), 4),
            },
            "ood_unfamiliar_qpsk_waveform": {
                "description": "Unfamiliar isolated QPSK bursts never seen in NR-01 training.",
                "false_nr_rate": round(float(np.mean((ood_qpsk_pred == 2) & (~ood_qpsk_abs))), 4),
                "abstention_rate": round(float(np.mean(ood_qpsk_abs)), 4),
            },
        },
        "model_path": str(destination),
    }
    return model, report


def predict_nr01_event(
    model: CompactNR1DCNN,
    iq_event: np.ndarray,
    *,
    confidence_threshold: float = 0.65,
) -> dict[str, Any]:
    """Run the NR-01 1D CNN on one recentered event segment with honest length/unknown handling."""
    seg = np.asarray(iq_event, dtype=np.complex64).reshape(-1)
    if seg.size < 1800:
        return {
            "model_id": "nr01-compact-1d-cnn-v1",
            "predicted_class": "unknown",
            "confidence": 0.0,
            "class_scores": {},
            "abstained": True,
            "rejection_reason": f"segment_too_short ({seg.size} samples < 1800 required for full SSB)",
        }

    if seg.size >= NR01_WINDOW_SAMPLES:
        # Center-crop to NR01_WINDOW_SAMPLES.
        offset = (seg.size - NR01_WINDOW_SAMPLES) // 2
        window = seg[offset : offset + NR01_WINDOW_SAMPLES]
    else:
        # Zero-pad symmetrically to NR01_WINDOW_SAMPLES (still >= 1800 samples).
        pad_left = (NR01_WINDOW_SAMPLES - seg.size) // 2
        pad_right = NR01_WINDOW_SAMPLES - seg.size - pad_left
        window = np.pad(seg, (pad_left, pad_right))

    x = normalize_iq_windows(window[None, :])
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(torch.from_numpy(x)), dim=-1).numpy()[0]

    top_idx = int(np.argmax(probs))
    top_conf = float(probs[top_idx])
    scores = {name: round(float(probs[i]), 4) for i, name in enumerate(NR01_CLASSES)}
    abstained = top_conf < confidence_threshold
    return {
        "model_id": "nr01-compact-1d-cnn-v1",
        "predicted_class": "unknown" if abstained else NR01_CLASSES[top_idx],
        "raw_top_class": NR01_CLASSES[top_idx],
        "confidence": round(top_conf, 4),
        "class_scores": scores,
        "abstained": abstained,
        "rejection_reason": "below_confidence_threshold" if abstained else None,
    }


def _gen_amc_window(
    rng: np.random.Generator,
    label: str,
    n_samples: int = 1024,
    sps: int = 16,
) -> np.ndarray:
    n_sym = n_samples // sps
    if label == "BPSK":
        symbols = rng.choice(np.array([-1.0, 1.0]), size=n_sym).astype(np.complex128)
    elif label == "QPSK":
        symbols = np.exp(1j * (np.pi / 4.0 + rng.integers(0, 4, size=n_sym) * (np.pi / 2.0)))
    elif label == "8PSK":
        symbols = np.exp(1j * (rng.integers(0, 8, size=n_sym) * (np.pi / 4.0)))
    else:
        raise ValueError(f"Unsupported AMC class: {label}")

    up = np.repeat(symbols, sps)
    taps = np.hanning(sps)
    taps /= np.sum(taps)
    sig = np.convolve(up, taps, mode="same")
    sig /= max(float(np.sqrt(np.mean(np.abs(sig) ** 2))), 1e-12)
    phase = rng.uniform(-np.pi, np.pi)
    cfo = rng.uniform(-0.002, 0.002)
    n = np.arange(n_samples, dtype=np.float64)
    sig = sig * np.exp(1j * (2.0 * np.pi * cfo * n + phase))
    snr_db = rng.uniform(2.0, 22.0)
    noise_rms = 10.0 ** (-snr_db / 20.0)
    noise = (
        rng.normal(0.0, noise_rms / np.sqrt(2.0), n_samples)
        + 1j * rng.normal(0.0, noise_rms / np.sqrt(2.0), n_samples)
    )
    return (sig + noise).astype(np.complex64)


def train_amc01_isolated_baseline(
    model_path: str | Path,
    *,
    seed: int = 7,
    examples_per_class: int = 120,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train the separate AMC-01 baseline for isolated single-carrier BPSK/QPSK/8PSK bursts."""
    rng = np.random.default_rng(seed)
    windows: list[np.ndarray] = []
    labels: list[str] = []
    for cls in AMC01_CLASSES:
        for _ in range(examples_per_class):
            windows.append(_gen_amc_window(rng, cls))
            labels.append(cls)

    feats = np.vstack([extract_features(w) for w in windows])
    y = np.asarray(labels)
    perm = rng.permutation(len(y))
    split_at = int(len(y) * 0.8)
    tr_idx, te_idx = perm[:split_at], perm[split_at:]

    clf = RandomForestClassifier(n_estimators=120, random_state=seed, n_jobs=-1)
    clf.fit(feats[tr_idx], y[tr_idx])
    preds = clf.predict(feats[te_idx])
    acc = float(np.mean(preds == y[te_idx]))

    bundle = {
        "model_id": "amc01-rf-isolated-v1",
        "classifier": clf,
        "class_names": list(AMC01_CLASSES),
        "confidence_threshold": 0.55,
        "supported_conditions": "Isolated single-carrier BPSK/QPSK/8PSK bursts only (not multi-modulation NR/OFDM).",
        "simulated_training_only": True,
    }
    dest = Path(model_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, dest)
    return bundle, {
        "experiment_id": "AMC-01-isolated-v1",
        "simulated_data_only": True,
        "classes": list(AMC01_CLASSES),
        "test_accuracy": round(acc, 4),
        "model_path": str(dest),
    }


def predict_amc01_event(
    amc_bundle: dict[str, Any],
    recentered_iq: np.ndarray,
    *,
    occupied_bw_99_hz: float,
    nr_sync_detected: bool,
    nr_model_class: str,
    validity_flags: tuple[str, ...],
) -> dict[str, Any]:
    """Run AMC-01 ONLY when conditions support isolated single-carrier modulation recognition."""
    if any(flag in validity_flags for flag in ("clipped", "overflow_gap_inside_event", "truncated_at_recording_boundary")):
        return {
            "model_id": amc_bundle["model_id"],
            "modulation": "unresolved_fault",
            "confidence": 0.0,
            "rejection_reason": f"receiver_or_capture_fault:{','.join(validity_flags)}",
        }
    if nr_sync_detected or nr_model_class == "non_nr_ofdm" or occupied_bw_99_hz > 3_500_000.0:
        return {
            "model_id": amc_bundle["model_id"],
            "modulation": "mixed_or_unresolved",
            "confidence": 0.0,
            "rejection_reason": "wideband_or_ofdm_multi_resource_waveform_not_single_carrier_amc",
        }
    if occupied_bw_99_hz < 180_000.0:
        return {
            "model_id": amc_bundle["model_id"],
            "modulation": "tone_or_unmodulated_cw",
            "confidence": 1.0,
            "rejection_reason": "narrowband_cw_tone_detected_by_dsp_obw",
        }

    seg = np.asarray(recentered_iq, dtype=np.complex64).reshape(-1)
    win = seg[:1024] if seg.size >= 1024 else seg
    if win.size < 128:
        return {
            "model_id": amc_bundle["model_id"],
            "modulation": "unknown",
            "confidence": 0.0,
            "rejection_reason": "segment_too_short_for_amc",
        }
    norm = win / max(float(np.sqrt(np.mean(np.abs(win) ** 2))), 1e-8)
    feat = extract_features(norm)[None, :]
    clf = amc_bundle["classifier"]
    probs = clf.predict_proba(feat)[0]
    classes = list(clf.classes_)
    top_idx = int(np.argmax(probs))
    conf = float(probs[top_idx])
    if conf < float(amc_bundle["confidence_threshold"]):
        return {
            "model_id": amc_bundle["model_id"],
            "modulation": "unknown",
            "confidence": round(conf, 4),
            "class_scores": {classes[i]: round(float(probs[i]), 4) for i in range(len(classes))},
            "rejection_reason": "below_amc_confidence_threshold",
        }
    return {
        "model_id": amc_bundle["model_id"],
        "modulation": classes[top_idx],
        "confidence": round(conf, 4),
        "class_scores": {classes[i]: round(float(probs[i]), 4) for i in range(len(classes))},
        "rejection_reason": None,
    }
