# Session Log & Experiment Register

## Session 01 — 2026-12-31 (Codex-to-Antigravity Handoff & Offline SigMF Pilot)

### 1. Verified Repository & Environment Baseline (Pre-Edit Audit)
- **Git commit before session:** `fe6c436` on `main` (clean working tree).
- **Surviving code:** `synthetic.py`, `features.py`, `cnn.py`, `deeprfsoc.py`, `plkg.py`, `__main__.py`, `tests/test_deeprfsoc.py`, `docs/lrp-topic-1-sdr-n78.md`.
- **Confirmed missing from repo/VM:** All raw datasets (`data/raw/`), processed arrays (`data/processed/`), historical checkpoints (`models/`), and previously uncommitted files (`nr_sync.py`, `orange.py`, `its_band.py`, `scripts/`).
- **Environment provisioned:** Linux Python 3.12.16 `.venv` (CPU-only) with `numpy 2.6.0`, `scipy 1.18.1`, `scikit-learn 1.10.0`, `joblib 1.6.0`, `torch 2.16.0+cpu`, `pytest 9.2.0`, and editable package install.

### 2. Milestone Achieved: Reproducible Offline SigMF + NR-01 + Review Pilot
Built the end-to-end offline replay architecture matching the planned USRP B210 / GNU Radio capture path:
- **Changed / added files:**
  - `src/rogue_detector/sigmf_io.py` — `cf32_le`/`ci16_le` SigMF reader/writer with SHA-512 integrity check and overflow/discontinuity segment metadata.
  - `src/rogue_detector/dsp.py` — Receiver health checks, Welch PSD & STFT spectrogram, 99% occupied bandwidth (linear power 0.5%–99.5% with explicit noise subtraction), activity segmentation, and zero-phase `recenter_and_decimate`.
  - `src/rogue_detector/nr_sync.py` — **Reconstruction** of 3GPP TS 38.211 30 kHz normal-CP NR PSS/SSS generator and 1,008-PCI verifier (no PBCH/MIB/SIB1 decoding; does not authenticate transmitters).
  - `src/rogue_detector/pilot_fixture.py` — Deterministic simulated N78 SigMF fixture (`pilot-n78-sim-001`, 15.36 MS/s @ 3.650 GHz, 8 injected events including known PCI 793, hidden friendly PCI 351, non-NR OFDM control, clipping, overflow gap, boundary truncation) + passband-recentering disproof test.
  - `src/rogue_detector/nr_pilot_ai.py` — Experiment `NR-01-pilot-v1` (2,560-sample / 166.7 µs windows, session- & PCI-disjoint splits, Energy/PSD vs. PSS/SSS Verifier vs. Compact 1D CNN + waveform-swap & OOD controls) and separate `AMC-01-isolated-v1` baseline.
  - `src/rogue_detector/review.py` — Section 10 field contract and Section 12 versioned inventory & unfamiliar-friendly review workflow.
  - `src/rogue_detector/pilot.py` and CLI subcommands `run-pilot` / `replay-sigmf` in `src/rogue_detector/__main__.py`.
  - `tests/test_nr_sync.py`, `tests/test_pilot.py`, `AGENTS.md`, and `pyproject.toml` (added `scipy>=1.12`).

### 3. Verified Evidence & Experiment Register

| Run / Check | Scope & Split | Result | Honest Limitation / Finding |
|---|---|---|---|
| **NR-01 Energy/PSD Baseline** | 144 held-out windows (session & PCI disjoint; 48 per class) | 84.72% acc, 68.75% NR recall, 14.58% false NR on `non_nr_ofdm` | Confuses bandwidth-matched non-NR OFDM with NR SSB. |
| **NR-01 3GPP PSS/SSS Verifier** | Identical 144 held-out windows | **100.0% NR recall**, **0.0%** false NR on `non_nr_ofdm` & `noise` (7.26 ms/win) | Exact physical-layer verification; does not classify noise vs. non-NR OFDM or decode MIB/SIB1. |
| **NR-01 Compact 1D CNN** | Identical 144 held-out windows (12 epochs CPU, 576 train / 144 val / 144 test) | **99.31% acc**, 97.92% NR recall, **0.0%** false NR on `non_nr_ofdm` & `noise` (0.21 ms/win — 35× faster) | **Critical OOD finding:** Closed-set softmax misclassified **97.92%** of unseen isolated QPSK bursts (and EVT-001 CW tone) as `nr_sync`, and dropped to **41.67%** recall on unseen low-SNR `[-6, 0]` dB + `±12 kHz` CFO NR windows. |
| **Waveform-Swap Control** | True NR test windows replaced with RMS-matched pure noise | **0.0%** false NR (**PASSED**) | Confirms CNN responds to waveform structure, not metadata or gain. |
| **Passband-Recentering Disproof** | 61.44 → 15.36 MS/s with PCI 793 at −19.72 MHz | Naive decimate-first: **0 detections** (`0.15/0.20`); Recenter-first: **PCI 793 detected** (`0.998/0.999`, 17.0 dB margin) (**PASSED**) | Directly prevents repeating the historical Orange −39.44 MHz passband failure. |
| **AMC-01 Isolated RF Baseline** | 360 simulated BPSK/QPSK/8PSK windows (80/20 split) | 65.28% test accuracy (confused EVT-002 QPSK as BPSK); properly returned `mixed_or_unresolved` on NR/OFDM | Placeholder baseline; needs a dedicated phase/constellation 1D CNN once isolated modulation data is targeted. |
| **Unfamiliar Friendly Base Station** | Replay of `pilot_n78_sim.sigmf-data` on `inv-sim-v1-frozen` → reconciled `inv-sim-v2-reconciled` | PCI 793 matched v1; hidden PCI 351 stayed `unfamiliar_authorization_pending` (0 auto-rogue); v2 reconciliation resolved PCI 351 while preserving v1 audit log (**PASSED**) | Synthetic inventory stand-ins; real commissioning reconciliation requires operator records. |
| **Unit & Integration Tests** | `.venv/bin/pytest -v` | **11/11 passed** in 8.11s (`test_deeprfsoc.py`, `test_nr_sync.py`, `test_pilot.py`) | Covers synthetic/simulated paths only. |

- **Local evidence paths (gitignored):**
  - `data/generated/pilot/pilot_n78_sim.{sigmf-data,sigmf-meta}` + `_ground_truth.json`
  - `models/nr01_pilot_1d_cnn.pt`, `models/amc01_pilot_rf.joblib`
  - `outputs/pilot/pilot_report.json`, `outputs/pilot/events_v1.csv`, `outputs/pilot/events_v2_reconciled.csv`

### 4. Agreed Branch Architecture (Mapped to Deliverables 4.1–4.5)
- `main` — Clean, tested integration branch holding shared SigMF I/Q & event schema contract.
- `pilot/offline-v1` — Frozen reference snapshot of the verified offline SigMF Pilot (11/11 tests passing).
- `sdr-signals` — **Deliverable 4.1 & LRP 4.1:** GNU Radio flowgraph, USRP B210 real-time 3.3–3.7 GHz capture, SigMF/DSP spectral features, recentering, and 3GPP NR PSS/SSS physical verification.
- `ai-models` — **Deliverables 4.2–4.3 & LRP 4.2:** Labelled 4-class I/Q dataset (≥ 1,000 captures), disjoint splits, new ML/DL classifiers (> 92% accuracy, < 5% false alarms target), and open-set `unknown` / anomaly detection.
- `threat-alerts-dashboard` — **Deliverables 4.4–4.5 & LRP 4.3:** Rogue/threat classification engine, authorized transmitter registry, real-time MQTT alert pipeline, web dashboard, and spectrum-management threat report template.
- `docs-lrp` — Written LRP chapters (4.1–4.3), Day 1–14 study guides, experiment comparisons, and viva/slide materials.
- *Scope note:* OSCD / LEVIR-CD optical satellite text in the Genesis/Scope sheet cells remains excluded from RF branches unless explicitly directed by project guides.

### 5. Next Smallest Actions
1. **Learning-First Kickoff:** Walk through how AI models work on raw I/Q vs. spectral features (1D CNN, embeddings, open-set `unknown` gating) before designing the new `ai-models` architecture, then proceed branch-wise.
2. **Experiment NR-02 (`ai-models`):** Fix the open-set OOD failure caught in NR-01 (97.92% false NR on unseen QPSK) with diverse negative strata, wider SNR/CFO augmentation, and open-set gating.
3. **Real I/Q Validation (`sdr-signals`):** Build the GNU Radio / USRP B210 capture flowgraph and validate `replay-sigmf` on a verified small real n78 capture.
