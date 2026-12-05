"""
Central configuration file for the Object Tracking Research Project.
Stores all folder paths, random seeds, dataset split ratios, tracker settings,
and model hyperparameters in one easy-to-read place.
"""

import os

# Base directory of the project
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

# Folder paths
DATA_DIR = os.path.join(PROJECT_DIR, "data")
OTB50_DIR = os.path.join(DATA_DIR, "OTB50")
PROCESSED_DATA_DIR = os.path.join(PROJECT_DIR, "processed_data")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
FIGURES_DIR = os.path.join(PROJECT_DIR, "figures")
SAVED_MODELS_DIR = os.path.join(PROJECT_DIR, "saved_models")
OUTPUT_VIDEOS_DIR = os.path.join(PROJECT_DIR, "output_videos")

# Path to the parent OTB-dataset-main downloader repo (one level up)
OTB_REPO_DIR = os.path.dirname(PROJECT_DIR)

# Reproducibility seed used across NumPy, scikit-learn, PyTorch, and splits
RANDOM_SEED = 42

# Video-sequence-level dataset split ratios (no frames from one video across splits)
TRAIN_RATIO = 0.60
VAL_RATIO = 0.20
TEST_RATIO = 0.20

# Base trackers used for the main reproduction and fast dynamic selection
CORE_BASE_TRACKERS = ["CSRT", "TLD", "MIL"]
ALL_BASE_TRACKERS = ["CSRT", "TLD", "MIL", "KCF"]

# Confidence and dynamic tracker selection thresholds
LOW_CONFIDENCE_THRESHOLD = 0.45
PERIODIC_CHECK_INTERVAL = 15

# Temporal window length for GRU model
SEQUENCE_WINDOW_LENGTH = 10

# PyTorch training hyperparameters for GRU
RNN_HIDDEN_DIM = 64
RNN_NUM_LAYERS = 2
RNN_BATCH_SIZE = 64
RNN_EPOCHS = 50
RNN_LEARNING_RATE = 0.001
RNN_EARLY_STOPPING_PATIENCE = 8

# Standard OTB evaluation thresholds
PRECISION_THRESHOLD_PX = 20.0
SUCCESS_IOU_THRESHOLDS = [0.5, 0.75]

# Reference published OTB-50 results from Das et al. (2025) - MMLT paper (Table 2)
# Stored strictly as published reference numbers, separate from our local runs.
PAPER_REFERENCE_OTB50 = {
    "Decision Tree (Paper)": {
        "OTE": 12.08,
        "Precision_20px": 0.92,
        "Success_Rate": 0.85,
        "FPS": 13.74,
    },
    "XGBoost (Paper)": {
        "OTE": 9.12,
        "Precision_20px": 0.92,
        "Success_Rate": 0.86,
        "FPS": 10.33,
    },
}

# Standard OTB-50 challenge attribute abbreviations
OTB_CHALLENGE_ATTRIBUTES = [
    "OCC",  # Occlusion
    "FM",   # Fast Motion
    "MB",   # Motion Blur
    "IV",   # Illumination Variation
    "SV",   # Scale Variation
    "BC",   # Background Clutter
    "DEF",  # Deformation
    "OV",   # Out of View
    "IPR",  # In-Plane Rotation
    "OPR",  # Out-of-Plane Rotation
    "LR",   # Low Resolution
]


def ensure_project_directories():
    """Create all output folders if they do not exist yet."""
    folders = [
        DATA_DIR,
        OTB50_DIR,
        PROCESSED_DATA_DIR,
        RESULTS_DIR,
        FIGURES_DIR,
        SAVED_MODELS_DIR,
        OUTPUT_VIDEOS_DIR,
    ]
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
