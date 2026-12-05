"""
Training script for the four active meta-learning models:
  Original paper models:
    1. Decision Tree Regressor
    2. XGBoost Regressor
  Proposed models:
    3. LightGBM Regressor
    4. GRU (PyTorch)

Trains each model independently, saves model files + training times + model sizes,
and saves GRU training & validation loss history.
"""

import json
import os
import random

import joblib
import numpy as np

import config
from extract_features import (
    build_temporal_sequences,
    decode_relative_predictions,
    encode_relative_targets,
    raw_to_relative_features,
)
from metrics import compute_sequence_metrics
from models.decision_tree import predict_decision_tree, save_decision_tree, train_decision_tree
from models.gru_model import predict_gru, save_gru, train_gru
from models.lightgbm_model import predict_lightgbm, save_lightgbm, train_lightgbm
from models.xgboost_model import predict_xgboost, save_xgboost, train_xgboost


def set_all_seeds(seed=config.RANDOM_SEED):
    """Set deterministic random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def get_file_size_mb(path):
    """Return file size in megabytes."""
    if not os.path.exists(path):
        return 0.0
    return os.path.getsize(path) / (1024.0 * 1024.0)


def train_and_validate_all_models(feature_mode="core", window_length=config.SEQUENCE_WINDOW_LENGTH):
    """
    Train all 6 meta-learners independently on either:
      - 'core': 19-D original MMLT inputs (fair comparison across all 6 models)
      - 'extended': 40-D extended motion + quality + availability inputs
      - 'dynamic': 40-D extended features with simulated partial-tracker availability masks
    """
    config.ensure_project_directories()
    set_all_seeds()

    npz_path = os.path.join(config.PROCESSED_DATA_DIR, "extracted_features.npz")
    if not os.path.exists(npz_path):
        raise FileNotFoundError(
            f"Missing extracted features at {npz_path}. Run extract_features.py first."
        )

    data = np.load(npz_path, allow_pickle=False)

    if feature_mode == "core":
        X_train_raw = data["X_train_core"]
        X_val_raw = data["X_val_core"]
        y_train_raw = data["y_train"]
        y_val_raw = data["y_val"]
        seq_train = data["seq_train"]
        seq_val = data["seq_val"]
        scaler_name = "core_scaler.joblib"
    elif feature_mode == "extended":
        X_train_raw = data["X_train_ext"]
        X_val_raw = data["X_val_ext"]
        y_train_raw = data["y_train"]
        y_val_raw = data["y_val"]
        seq_train = data["seq_train"]
        seq_val = data["seq_val"]
        scaler_name = "ext_scaler.joblib"
    elif feature_mode == "dynamic":
        X_train_raw = data["X_train_dyn"]
        X_val_raw = data["X_val_dyn"]
        y_train_raw = data["y_train_dyn"]
        y_val_raw = data["y_val_dyn"]
        seq_train = data["seq_train_dyn"]
        seq_val = data["seq_val_dyn"]
        scaler_name = "dyn_scaler.joblib"
    else:
        raise ValueError(f"Unsupported feature_mode: {feature_mode}")

    # Convert absolute pixel features/targets to relative anchor-normalized representation
    from sklearn.preprocessing import StandardScaler

    X_train_rel, anchor_train = raw_to_relative_features(X_train_raw, feature_mode=feature_mode)
    X_val_rel, anchor_val = raw_to_relative_features(X_val_raw, feature_mode=feature_mode)

    scaler = StandardScaler().fit(X_train_rel)
    joblib.dump(scaler, os.path.join(config.SAVED_MODELS_DIR, scaler_name))
    X_train = scaler.transform(X_train_rel)
    X_val = scaler.transform(X_val_rel)

    y_train = encode_relative_targets(y_train_raw, anchor_train)
    y_val = encode_relative_targets(y_val_raw, anchor_val)

    # Also build target scaler for stable GRU training, fitted on train relative targets only
    y_scaler = StandardScaler().fit(y_train)
    y_train_norm = y_scaler.transform(y_train)
    y_val_norm = y_scaler.transform(y_val)
    joblib.dump(
        y_scaler,
        os.path.join(config.SAVED_MODELS_DIR, f"target_scaler_{feature_mode}.joblib"),
    )

    # Build 3D sequences for GRU
    X_train_seq, y_train_seq_norm = build_temporal_sequences(
        X_train, y_train_norm, seq_train, window_size=window_length
    )
    X_val_seq, y_val_seq_norm = build_temporal_sequences(
        X_val, y_val_norm, seq_val, window_size=window_length
    )
    _, y_val_seq_raw = build_temporal_sequences(
        X_val, y_val_raw, seq_val, window_size=window_length
    )
    _, anchor_val_seq = build_temporal_sequences(
        X_val, anchor_val, seq_val, window_size=window_length
    )

    training_summary = {}

    # ------------------------------------------------------------------
    # 1. Decision Tree Regressor
    # ------------------------------------------------------------------
    print(f"\n[{feature_mode}] Training Model 1: Decision Tree...")
    dt_model, dt_time = train_decision_tree(X_train, y_train)
    dt_path = os.path.join(config.SAVED_MODELS_DIR, f"decision_tree_{feature_mode}.joblib")
    save_decision_tree(dt_model, dt_path)
    dt_val_pred_rel = predict_decision_tree(dt_model, X_val)
    dt_val_pred = decode_relative_predictions(dt_val_pred_rel, anchor_val)
    dt_val_m = compute_sequence_metrics(dt_val_pred, y_val_raw)
    training_summary["decision_tree"] = {
        "train_time_sec": dt_time,
        "model_size_mb": get_file_size_mb(dt_path),
        "val_OTE": dt_val_m["OTE"],
        "val_Precision_20px": dt_val_m["Precision_20px"],
        "val_Success_0_5": dt_val_m["Success_0_5"],
        "val_Success_AUC": dt_val_m["Success_AUC"],
        "val_Average_IoU": dt_val_m["Average_IoU"],
    }

    # ------------------------------------------------------------------
    # 2. XGBoost Regressor
    # ------------------------------------------------------------------
    print(f"[{feature_mode}] Training Model 2: XGBoost...")
    xgb_model, xgb_time = train_xgboost(X_train, y_train)
    xgb_path = os.path.join(config.SAVED_MODELS_DIR, f"xgboost_{feature_mode}.joblib")
    save_xgboost(xgb_model, xgb_path)
    xgb_val_pred_rel = predict_xgboost(xgb_model, X_val)
    xgb_val_pred = decode_relative_predictions(xgb_val_pred_rel, anchor_val)
    xgb_val_m = compute_sequence_metrics(xgb_val_pred, y_val_raw)
    training_summary["xgboost"] = {
        "train_time_sec": xgb_time,
        "model_size_mb": get_file_size_mb(xgb_path),
        "val_OTE": xgb_val_m["OTE"],
        "val_Precision_20px": xgb_val_m["Precision_20px"],
        "val_Success_0_5": xgb_val_m["Success_0_5"],
        "val_Success_AUC": xgb_val_m["Success_AUC"],
        "val_Average_IoU": xgb_val_m["Average_IoU"],
    }

    # ------------------------------------------------------------------
    # 3. LightGBM Regressor
    # ------------------------------------------------------------------
    print(f"[{feature_mode}] Training Model 3: LightGBM...")
    lgb_model, lgb_time = train_lightgbm(X_train, y_train)
    lgb_path = os.path.join(config.SAVED_MODELS_DIR, f"lightgbm_{feature_mode}.joblib")
    save_lightgbm(lgb_model, lgb_path)
    lgb_val_pred_rel = predict_lightgbm(lgb_model, X_val)
    lgb_val_pred = decode_relative_predictions(lgb_val_pred_rel, anchor_val)
    lgb_val_m = compute_sequence_metrics(lgb_val_pred, y_val_raw)
    training_summary["lightgbm"] = {
        "train_time_sec": lgb_time,
        "model_size_mb": get_file_size_mb(lgb_path),
        "val_OTE": lgb_val_m["OTE"],
        "val_Precision_20px": lgb_val_m["Precision_20px"],
        "val_Success_0_5": lgb_val_m["Success_0_5"],
        "val_Success_AUC": lgb_val_m["Success_AUC"],
        "val_Average_IoU": lgb_val_m["Average_IoU"],
    }

    # ------------------------------------------------------------------
    # 4. PyTorch GRU
    # ------------------------------------------------------------------
    print(f"[{feature_mode}] Training Model 4: GRU (window={window_length})...")
    gru_model, gru_hist, gru_time = train_gru(
        X_train_seq, y_train_seq_norm, X_val_seq, y_val_seq_norm
    )
    gru_path = os.path.join(config.SAVED_MODELS_DIR, f"gru_{feature_mode}.pt")
    save_gru(
        gru_model,
        gru_path,
        {
            "input_dim": int(X_train_seq.shape[2]),
            "hidden_dim": config.RNN_HIDDEN_DIM,
            "num_layers": config.RNN_NUM_LAYERS,
            "window_length": window_length,
        },
    )
    gru_val_pred_norm = predict_gru(gru_model, X_val_seq)
    gru_val_pred_rel = y_scaler.inverse_transform(gru_val_pred_norm)
    gru_val_pred = decode_relative_predictions(gru_val_pred_rel, anchor_val_seq)
    gru_val_m = compute_sequence_metrics(gru_val_pred, y_val_seq_raw)
    training_summary["gru"] = {
        "train_time_sec": gru_time,
        "model_size_mb": get_file_size_mb(gru_path),
        "val_OTE": gru_val_m["OTE"],
        "val_Precision_20px": gru_val_m["Precision_20px"],
        "val_Success_0_5": gru_val_m["Success_0_5"],
        "val_Success_AUC": gru_val_m["Success_AUC"],
        "val_Average_IoU": gru_val_m["Average_IoU"],
        "history": gru_hist,
    }

    summary_path = os.path.join(config.RESULTS_DIR, f"training_validation_{feature_mode}.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(training_summary, f, indent=2)

    print(f"\n[DONE] Saved training & validation summary to {summary_path}")
    return training_summary


if __name__ == "__main__":
    train_and_validate_all_models("core")
    train_and_validate_all_models("extended")
    train_and_validate_all_models("dynamic")
