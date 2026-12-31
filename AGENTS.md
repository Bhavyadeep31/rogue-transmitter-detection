# Project Engineering Rules — 5G NR n78 Rogue Transmitter Detection

This repository implements an educational, receive-only SDR spectrum monitoring and AI signal-analysis prototype for 3GPP 5G NR band n78 (3.3–3.7 GHz).

## Core Engineering Guardrails (Carried Forward from Codex Handoff)

1. **Primary Objective:** Build a passive receiver whose AI infers signal properties directly from baseband I/Q (SigMF offline replay now; GNU Radio / USRP B210 stream later), explains the evidence, knows when to return `unknown`, and helps a human reviewer assess transmitter authorization.
2. **Never Conflate Anomaly with Unauthorized/Rogue:** Keep waveform/NR detection, modulation classification, anomaly flagging, inventory match, and authorization status as **independent fields**. A legitimate newly commissioned station absent from the frozen inventory MUST stay `unfamiliar_authorization_pending`, never auto-labeled `rogue`.
3. **Separate Model Obligations:**
   - **NR Sync Detection (NR-01+):** Answers whether a properly sized window (> 143 µs for 30 kHz normal-CP 4-symbol SSB) contains a complete NR synchronization burst. Always benchmark against an Energy/PSD baseline and the 3GPP TS 38.211 PSS/SSS verifier on identical windows, including hard `non_nr_ofdm` and unfamiliar OOD controls.
   - **Automatic Modulation Classification (AMC-01+):** Runs ONLY on isolated single-carrier waveforms. Return `mixed_or_unresolved` for wideband/OFDM/NR multi-resource bursts.
   - **One-class anomaly profiling** alone cannot satisfy NR identification, modulation classification, or authorization.
4. **Prevent Repeating Historical Failure Modes:**
   - **Passband clipping:** Always translate a target frequency offset to baseband 0 Hz *before* low-pass filtering and decimation.
   - **Window duration:** Verify that input window duration exceeds the physical symbol/burst duration (e.g., 500 samples at 25 MS/s = 20 µs < 33.3 µs 30 kHz OFDM symbol).
   - **Split hygiene:** Create session/transmitter/PCI-disjoint split groups *before* cropping or augmentation. Never leak siblings across train/val/test.
   - **Closed-set overconfidence:** Always test models on unfamiliar waveforms and unseen SNR/CFO conditions; pair fast neural screeners with physical-layer verifiers or open-set gating.
   - **Honest missing-model behavior:** Never invent AI predictions when weights are absent; emit `model_missing`.
5. **Data Provenance & Ethics:**
   - Receive-only work only. Never transmit over the air without explicit lawful authorization.
   - Keep raw captures immutable under `data/raw/`; keep generated/simulated fixtures explicitly tagged `"simulated": true` under `data/generated/` (gitignored).
   - Confirm large downloads, long training runs, destructive edits, and external publications with the owner before running.
6. **Teaching & Session Continuity:**
   - Explain DSP/RF/ML concepts in plain English when the next engineering decision depends on them (intuition, one equation with units, worked example, check question).
   - Update `docs/SESSION_LOG.md` at the end of every working session with verified milestones, changed files, evidence paths, disproof outcomes, and the next smallest action.
