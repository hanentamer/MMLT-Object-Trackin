# Final Project Report — MMLT Research Paper Reproduction & Comparison

## 1. Project Overview & Academic Scope

This project reproduces and evaluates **MMLT: Efficient object tracking through machine learning-based meta-learning** (*Das et al., Results in Engineering, 2025*) on the OTB-50 benchmark, using OpenCV base trackers (**CSRT**, **TLD**, **MIL**, **KCF**) and four meta-learners:
- **Original Paper Reference Models:** `Decision Tree`, `XGBoost`
- **Additional Comparison Models:** `LightGBM`, `GRU` (PyTorch)

All evaluations follow a strict **sequence-level split** (`seed = 42`) with zero frame-level data leakage between training, validation, and testing, and preserve pre-revision models and results in `archive/before_revision/`.

---

## 2. Dataset & Evaluation Protocol

- **Dataset:** 39 available OTB-50 sequences totaling **20,981 frames** (11 of the 50 sequences could not be retrieved due to Wayback Machine HTTP 404/429 errors; existing sequences and annotations were preserved intact).
- **Sequence-Level Split (`seed=42`):**
  - **Train:** 23 sequences (12,517 frames)
  - **Validation:** 8 sequences (`Basketball`, `BlurBody`, `Couple`, `Deer`, `Football`, `Skating2-1`, `Trellis`, `Walking2` — 3,166 frames)
  - **Test (Held-out):** 8 sequences
- **Metrics:** `Precision@20px`, `Success@0.5`, `Success@0.75`, `Success AUC`, `OTE` (Average Center Location Error in px), `Average IoU`, `RMSE`, `Failure Rate` (calibrated internal confidence `< 0.25`), `FPS`, and `Latency (ms)`.

---

## 3. Root-Cause Diagnosis & Verified Fixes

Before this revision, `Decision Tree` (`Precision@20px = 9.44%`, `OTE = 132.70 px`) and `XGBoost` (`Precision@20px = 21.00%`, `OTE = 85.10 px`) performed far below both the published paper (`92%`) and standalone `CSRT` (`81.56%`). Investigation identified three verified implementation causes:

1. **Absolute Pixel Regression Across Unseen Videos:**
   Meta-learners were trained to regress raw pixel coordinates `[gt_x, gt_y, gt_w, gt_h]` from raw pixel inputs across videos of different resolutions and trajectories. Tree-based models output piecewise-constant leaf means and cannot extrapolate `y ≈ csrt_x` to unseen test sequences, causing autoregressive `O_{t-1}` feedback drift.
   - **Fix (`extract_features.py`, `train.py`, `run_tracking.py`, `app.py`):** Added `raw_to_relative_features`, `encode_relative_targets`, and `decode_relative_predictions` to express tracker boxes and previous output `O_{t-1}` as translation- and scale-invariant offsets relative to the primary anchor (`CSRT`, or `KCF` in dynamic fast mode), predicting bounded residuals (`[-0.5, 0.5]` center, `[-0.3, 0.3]` size).
2. **Inflated Appearance Confidence & `0%` Failure Reporting:**
   `estimate_tracker_confidence` in `trackers/base_trackers.py` mapped HSV histogram correlation via `(corr + 1.0) / 2.0`, assigning `0.50` appearance score (`~0.70` total confidence) even to drifted `TLD`/`MIL` boxes on uncorrelated background (`corr <= 0`).
   - **Fix (`trackers/base_trackers.py`, `run_tracking.py`):** Calibrated `app_score = np.clip(corr, 0.0, 1.0)` and `confidence = app_score * (0.6 + 0.4 * motion_score)`, and updated failure flagging to `max_conf < 0.25`.
3. **Tree Overfitting to Noisy Base Trackers:**
   `TLD` (`125.51 px` OTE) and `MIL` (`104.66 px` OTE) drift on many frames. Regularizing tree depth/leaf size (`Decision Tree: max_depth=5, min_samples_leaf=80`; `XGBoost/LightGBM: L1 loss, max_depth=4, reg_lambda=10.0`) prevented noisy outlier frames from corrupting predictions.

---

## 4. Comparison Tables

### Table 1: Original MMLT Paper vs. Our Reproduction (Before & After Fixes)

| Model | Setting | OTE (px) ↓ | Precision@20px ↑ | Success@0.5 ↑ | Success AUC ↑ | FPS ↑ |
|---|---|---:|---:|---:|---:|---:|
| **Decision Tree (Paper)** | Published OTB-50 | 12.08 | 0.9200 | 0.8500 | — | 13.74 |
| **Decision Tree (Ours - Before Fix)** | Held-out Test (8 seqs) | 132.70 | 0.0944 | 0.0484 | 0.1269 | 11.53 |
| **Decision Tree (Ours - After Fix)** | Held-out Test (8 seqs) | **34.90** | **0.8099** | **0.6292** | **0.5399** | **11.90** |
| **XGBoost (Paper)** | Published OTB-50 | 9.12 | 0.9200 | 0.8600 | — | 10.33 |
| **XGBoost (Ours - Before Fix)** | Held-out Test (8 seqs) | 85.10 | 0.2100 | 0.3064 | 0.2862 | 9.09 |
| **XGBoost (Ours - After Fix)** | Held-out Test (8 seqs) | **35.15** | **0.7602** | **0.5836** | **0.5125** | **9.22** |
| **Final Proposed: XGBoost + Preproc** | Held-out Test (8 seqs) | **34.02** | **0.8001** | **0.5834** | **0.5196** | **8.99** |

> **Why a gap remains vs. the published paper:** (1) Our benchmark uses a strict **sequence-level split** (unseen test videos) rather than frame-level splitting or all 50 OTB-50 sequences (11 sequences unavailable); (2) OpenCV `TLD` (`125.51 px` OTE) and `MIL` (`104.66 px` OTE) in OpenCV 4.13 drift frequently on fast-motion/occlusion test sequences, limiting ensemble upper bound when `CSRT` is already the strongest base tracker.

---

### Table 2: Original Meta-Learners vs. Additional Models & Base Trackers (Test Split)

| Category | Model | OTE (px) ↓ | Avg IoU ↑ | Precision@20px ↑ | Success@0.5 ↑ | Success AUC ↑ | Failure Rate | FPS ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Base Tracker | **CSRT** | 33.10 | 0.5614 | 0.8156 | 0.6567 | 0.5654 | 0.0002 | 48.62 |
| Base Tracker | **KCF** | 84.35 | 0.2863 | 0.3721 | 0.2922 | 0.2969 | 0.5726 | 552.68 |
| Base Tracker | **MIL** | 104.66 | 0.2964 | 0.3569 | 0.2996 | 0.3055 | 0.0000 | 23.20 |
| Base Tracker | **TLD** | 125.51 | 0.2492 | 0.2998 | 0.2893 | 0.2628 | 0.0391 | 47.62 |
| Original Meta-Learner | **Decision Tree** | 34.90 | 0.5370 | 0.8099 | 0.6292 | 0.5399 | 0.0355 | 11.90 |
| Original Meta-Learner | **XGBoost** | 35.15 | 0.5092 | 0.7602 | 0.5836 | 0.5125 | 0.0509 | 9.22 |
| Additional Model | **LightGBM** | 36.42 | 0.5057 | 0.7528 | 0.6119 | 0.5087 | 0.0826 | 8.94 |
| Additional Model | **GRU (PyTorch)** | 41.82 | 0.4485 | 0.6493 | 0.3940 | 0.4519 | 0.0492 | 11.56 |

- **Why standalone CSRT outperforms meta-learners in Precision/FPS:** On these 8 test sequences, `CSRT` alone achieves `81.56%` Precision@20px and `48.62 FPS`, whereas `TLD` (`29.98%`) and `MIL` (`35.69%`) are much weaker. Running all three base trackers sequentially lowers meta-learner speed to `~9–12 FPS`, while noisy `TLD`/`MIL` predictions occasionally pull the meta-learner away from `CSRT` (though on `Val`, `Decision Tree` and `XGBoost` beat `CSRT` on `Success@0.5`: `68.3%` and `71.1%` vs. `60.3%`).
- **Why GRU and LightGBM perform slightly lower:** `LightGBM` (`75.28%`) closely tracks `XGBoost` (`76.02%`) with faster training (`0.41s` vs. `1.89s`). `GRU` (`64.93%`) trains on 10-frame sliding windows (`26.85s`) and suffers from small-dataset sequence overfitting (early stopping at epoch 9) and autoregressive error accumulation across windows.

---

### Table 3: Before vs. After Improvements (Validation Selection & Test Ablation)

| Configuration | Split | OTE (px) ↓ | Avg IoU ↑ | Precision@20px ↑ | Success@0.5 ↑ | Success AUC ↑ | FPS ↑ | Selected? |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **XGBoost (Baseline)** | Val | 17.04 | — | 0.8173 | 0.7108 | 0.5487 | 9.23 | Reference |
| **+ Kalman Filter** | Val | 18.22 | — | 0.7760 | 0.7139 | 0.5524 | 8.96 | No (Precision ↓ -4.1%) |
| **+ Dynamic Selection** | Val | 27.22 | — | 0.6175 | 0.3125 | 0.3942 | 21.00 | No (AUC ↓ -0.15) |
| **+ Adaptive Preprocessing** | Val | **16.79** | — | **0.8173** | **0.7262** | **0.5605** | 9.15 | **Yes (Strict Gain)** |
| **+ Appearance Re-detection** | Val | 33.84 | — | 0.7703 | 0.6994 | 0.5331 | 9.07 | No (OTE ↑ +16.8 px) |
| **Exp6 XGBoost (Baseline)** | Test | 35.15 | 0.5092 | 0.7602 | 0.5836 | 0.5125 | 9.22 | Reference |
| **Exp11 +Kalman** | Test | 41.35 | 0.4714 | 0.6987 | 0.5394 | 0.4754 | 8.92 | Hurt accuracy |
| **Exp12 +DynamicSel** | Test | 56.82 | 0.4086 | 0.5852 | 0.3708 | 0.4127 | 17.95 | 1.95x faster, accuracy ↓ |
| **Exp13 +Preproc** | Test | 34.52 | 0.5067 | 0.7794 | 0.5848 | 0.5102 | 8.94 | Improved OTE & Prec |
| **Exp14 +Redetect** | Test | 54.72 | 0.4834 | 0.7000 | 0.5529 | 0.4871 | 8.59 | False positives |
| **Exp15 Final Proposed (XGB+Preproc)** | Test | **34.02** | **0.5163** | **0.8001** | **0.5834** | **0.5196** | **8.99** | **Final Selected** |

#### Improvement Analysis
- **Adaptive Image Preprocessing (`CLAHE` / Gamma / Denoising):** Improves contrast under illumination variation without altering motion; strictly improved validation `SR@0.5` (`0.7108 → 0.7262`) and `AUC` (`0.5487 → 0.5605`), and improved test `Precision@20px` (`0.7602 → 0.8001`) and `OTE` (`35.15 → 34.02 px`).
- **Dynamic Tracker Selection (`KCF` fast path):** Doubles speed (`9.22 → 17.95 FPS` on Test, `21.00 FPS` on Val) by skipping `CSRT/TLD/MIL` when `KCF` is confident, but `KCF` lacks scale adaptation and drifts before fallback triggers (`Precision` drops `-17.5%`). Useful only when real-time FPS is prioritized over accuracy.
- **Kalman Filter:** Smooths jitter slightly, but constant-velocity lag hurts Precision (`-4.1%` Val, `-6.1%` Test) during abrupt motion.
- **Appearance-based Re-detection:** Template matching triggers false positives on cluttered backgrounds when target appearance changes (`OTE` worsens `+16.8 px` Val, `+19.6 px` Test).

---

## 5. Interactive Streamlit Demo (`app.py`)

- **Target Selection:** Supports **Automatic Object Detection** (YOLOv8n `saved_models/yolov8n.pt` on frame 0 with searchable class dropdown and numbered multi-object selection) and **Manual Selection** (`st_canvas` click-and-drag bounding box with automatic coordinate rescaling).
- **Modes & Monitoring:** Supports **Fast Mode** (640px max dimension) and **Full Quality Mode**, optional frame skipping, live preview, progress/FPS/ETA, Stop button, and optional identity-preserving YOLO verification.
- **Honest Status Reporting:** Separates internal tracking confidence statuses (`Tracking`, `Low Confidence`, `Suspected Drift`, `Target Lost`, `Recovering`, `Recovered`) from ground-truth accuracy metrics (never fabricates IoU/Precision on unannotated uploaded videos).

---

## 6. Generated Plots & Artifacts

- **Comparison CSVs:** `results/all_experiments_comparison.csv`, `results/paper_reference_otb50.csv`, `results/final_system_selection.json`
- **Pre-Revision Archive:** `archive/before_revision/`
- **Updated Plots (`figures/`):**
  - `figures/precision_plot.png`
  - `figures/success_plot.png`
  - `figures/ote_comparison.png`
  - `figures/fps_comparison.png`
  - `figures/ablation_study_comparison.png`
  - `figures/gru_loss_curve.png`
  - `figures/challenge_performance_heatmap.png`
