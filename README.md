# Efficient Object Tracking through Machine Learning-Based Meta-Learning (MMLT Reproduction & Improvements)

A clean, modular, beginner-friendly Python implementation reproducing and extending:

> **Bibek Das, Asfak Ali, Suvojit Acharjee, Jaroslav Frnda, Sheli Sinha Chaudhuri (2025)**  
> *"MMLT: Efficient object tracking through machine learning-based meta-learning"*, Results in Engineering 26 (2025) 104768.

## Project Structure

```text
Object_Tracking_Project/
├── data/                   # Downloaded OTB-50 ZIPs and extracted sequences
├── processed_data/         # Dataset manifest, sequence-level splits, extracted features
├── models/                 # 4 active meta-learning models (+ archived models in archive/)
│   ├── decision_tree.py    # Original paper main model
│   ├── xgboost_model.py    # Original paper lowest-OTE model
│   ├── lightgbm_model.py   # Proposed gradient-boosted tree model
│   └── gru_model.py        # Proposed PyTorch temporal GRU model
├── trackers/
│   ├── base_trackers.py    # OpenCV CSRT, TLD, MIL, KCF wrappers + confidence estimation
│   └── dynamic_selection.py# Fast-path KCF + confidence-triggered CSRT/TLD/MIL
├── improvements/
│   ├── kalman_filter.py    # 6D constant-velocity Kalman Filter with gated updates
│   ├── preprocessing.py    # Adaptive CLAHE, gamma correction, Gaussian denoising
│   └── redetection.py      # Template + HSV histogram target recovery
├── results/                # Evaluation JSONs and CSV comparison tables
├── figures/                # Research plots and sample GT visualizations
├── saved_models/           # Trained joblib / PyTorch weights and scalers
├── output_videos/          # Annotated tracking comparison videos
├── config.py
├── prepare_dataset.py
├── extract_features.py
├── train.py
├── evaluate.py
├── metrics.py
├── visualize.py
├── run_tracking.py
├── run_experiments.py
├── tests.py
├── app.py
└── requirements.txt
```

## Setup & Installation

```bash
pip install -r requirements.txt
```

## Step-by-Step Execution

1. **Run unit tests** (bounding box conversions, IoU, zero-leakage splitting, tracker init):
   ```bash
   python tests.py
   ```
2. **Prepare and validate OTB-50** (downloads from Wayback Machine links in `../files.txt`, checks frames/GT, creates sequence-level 60/20/20 Train/Val/Test split):
   ```bash
   python prepare_dataset.py
   ```
3. **Run all 15 experiments, ablation study, plots, and sample videos**:
   ```bash
   python run_experiments.py
   ```
4. **Launch the Streamlit interactive app**:
   ```bash
   streamlit run app.py
   ```

## Evaluation Protocol & Assumptions
- **Zero data leakage:** Splits are strictly at the **video-sequence level**; scalers are fit on training data only.
- **First-frame initialization:** Every tracker is initialized exclusively from frame 0's ground truth box. Test ground truth is never used for predictions, confidence scores, or updates.
- **Offline regression approximation:** Standard tree/RNN regressors are trained offline on sequence-level training splits rather than performing test-time supervised updates.
- **Consistent bounding box format:** All internal coordinates use `[x_center, y_center, width, height]`.
