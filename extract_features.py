"""
Feature extraction pipeline for original and improved meta-learning models.

Responsibilities:
1. Run base trackers (CSRT, TLD, MIL, and KCF) across Train, Validation, and Test
   sequences (initialized ONLY from frame 0's ground truth).
2. Extract two cleanly separated feature sets:
   - CORE features (reproducing MMLT 2025):
     CSRT (x,y,w,h,conf), TLD (x,y,w,h,conf), MIL (x,y,w,h,conf),
     plus previous tracking output O_{t-1} (x,y,w,h) -> 19 features.
   - EXTENDED features (for improved & dynamic models):
     Core features + KCF (x,y,w,h,conf) + tracker availability flags (4)
     + target velocity (vx, vy), position/size deltas (dx, dy, dw, dh),
     area, aspect ratio, inter-tracker agreement, motion consistency,
     image brightness, and blur level.
3. Also build dynamic-availability augmented training rows so a meta-learner can
   accurately handle partial/inactive tracker subsets during Dynamic Selection.
4. Fit StandardScaler strictly on training features (zero data leakage) and save
   cached datasets (.npz / .csv) to avoid repeating expensive tracking runs.
"""

import json
import os

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

import config
from improvements.preprocessing import estimate_image_quality
from metrics import compute_iou
from trackers.base_trackers import create_tracker_state, update_tracker_state

CORE_FEATURE_NAMES = [
    "csrt_x", "csrt_y", "csrt_w", "csrt_h", "csrt_conf",
    "tld_x", "tld_y", "tld_w", "tld_h", "tld_conf",
    "mil_x", "mil_y", "mil_w", "mil_h", "mil_conf",
    "prev_x", "prev_y", "prev_w", "prev_h",
]

EXTENDED_EXTRA_NAMES = [
    "kcf_x", "kcf_y", "kcf_w", "kcf_h", "kcf_conf",
    "avail_csrt", "avail_tld", "avail_mil", "avail_kcf",
    "vel_x", "vel_y", "dx", "dy", "dw", "dh",
    "area", "aspect_ratio", "tracker_agreement", "motion_consistency",
    "img_brightness", "img_blur",
]

EXTENDED_FEATURE_NAMES = CORE_FEATURE_NAMES + EXTENDED_EXTRA_NAMES
TARGET_NAMES = ["gt_x", "gt_y", "gt_w", "gt_h"]


def compute_tracker_agreement(boxes_list):
    """
    Compute average pairwise IoU across active base tracker boxes in [0, 1].
    """
    if len(boxes_list) < 2:
        return 1.0
    ious = []
    for i in range(len(boxes_list)):
        for j in range(i + 1, len(boxes_list)):
            ious.append(compute_iou(boxes_list[i], boxes_list[j]))
    return float(np.mean(ious)) if ious else 1.0


def build_frame_feature_vectors(
    tracker_outputs,
    availability,
    prev_box,
    prev_prev_box,
    img_quality,
):
    """
    Construct both the 19-D CORE feature vector and the 40-D EXTENDED feature vector
    for a single frame without using ground truth.
    """
    csrt = tracker_outputs["CSRT"]
    tld = tracker_outputs["TLD"]
    mil = tracker_outputs["MIL"]
    kcf = tracker_outputs.get(
        "KCF", {"box_cwh": prev_box, "confidence": 0.0, "success": False}
    )

    core_vec = [
        *csrt["box_cwh"], float(csrt["confidence"]),
        *tld["box_cwh"], float(tld["confidence"]),
        *mil["box_cwh"], float(mil["confidence"]),
        *prev_box,
    ]

    # Collect currently active boxes to estimate consensus & velocity
    active_boxes = []
    for name in config.ALL_BASE_TRACKERS:
        if availability.get(name, 0.0) > 0.5 and name in tracker_outputs:
            active_boxes.append(tracker_outputs[name]["box_cwh"])
    if not active_boxes:
        active_boxes = [prev_box]

    mean_active_box = np.mean(np.asarray(active_boxes, dtype=np.float64), axis=0)
    agreement = compute_tracker_agreement(active_boxes)

    # Motion features relative to previous predictions
    dx = float(mean_active_box[0] - prev_box[0])
    dy = float(mean_active_box[1] - prev_box[1])
    dw = float(mean_active_box[2] - prev_box[2])
    dh = float(mean_active_box[3] - prev_box[3])

    if prev_prev_box is not None:
        vel_x = float(prev_box[0] - prev_prev_box[0])
        vel_y = float(prev_box[1] - prev_prev_box[1])
    else:
        vel_x, vel_y = dx, dy

    diag = max(10.0, float(np.hypot(prev_box[2], prev_box[3])))
    acc_err = float(np.hypot(dx - vel_x, dy - vel_y))
    motion_consistency = float(np.exp(-0.5 * (acc_err / diag) ** 2))

    area = float(max(1.0, prev_box[2] * prev_box[3]))
    aspect_ratio = float(prev_box[2] / max(1.0, prev_box[3]))

    extra_vec = [
        *kcf["box_cwh"], float(kcf["confidence"]),
        float(availability.get("CSRT", 0.0)),
        float(availability.get("TLD", 0.0)),
        float(availability.get("MIL", 0.0)),
        float(availability.get("KCF", 0.0)),
        vel_x, vel_y, dx, dy, dw, dh,
        area, aspect_ratio, agreement, motion_consistency,
        float(img_quality["brightness"]),
        float(img_quality["blur_score"]),
    ]

    return core_vec, core_vec + extra_vec


def _extract_sequence_base_runs(seq):
    """
    Run CSRT, TLD, MIL, and KCF independently on one sequence (init from frame 0 GT).
    Returns per-frame outputs, quality metrics, and ground-truth boxes.
    """
    image_paths = seq["image_paths"]
    gt_boxes = seq["gt_boxes_cwh"]
    first_frame = cv2.imread(image_paths[0])
    init_box = gt_boxes[0]

    states = {
        name: create_tracker_state(name, first_frame, init_box)
        for name in config.ALL_BASE_TRACKERS
    }

    frame_records = []
    # Frame 0: trackers initialized at GT
    q0 = estimate_image_quality(first_frame)
    frame_records.append({
        "frame_idx": 0,
        "outputs": {
            name: {"box_cwh": list(init_box), "confidence": 1.0, "success": True}
            for name in config.ALL_BASE_TRACKERS
        },
        "quality": q0,
        "gt_box": list(init_box),
    })

    for f_idx in range(1, len(image_paths)):
        frame = cv2.imread(image_paths[f_idx])
        if frame is None:
            continue
        qual = estimate_image_quality(frame)
        outs = {}
        for name in config.ALL_BASE_TRACKERS:
            outs[name] = update_tracker_state(states[name], frame)
        frame_records.append({
            "frame_idx": f_idx,
            "outputs": outs,
            "quality": qual,
            "gt_box": list(gt_boxes[f_idx]),
        })

    return frame_records


def _records_to_rows(seq_name, split_name, frame_records, availability_mode="all"):
    """
    Convert raw tracker frame records into tabular feature rows.
    availability_mode can be:
        - 'all': all trackers active
        - 'kcf_only': simulates Dynamic Selection fast mode (KCF active, CSRT/TLD/MIL masked)
        - 'kcf_csrt': simulates Dynamic Selection fallback mode (KCF + CSRT active)
    """
    core_rows = []
    ext_rows = []
    targets = []
    meta_rows = []

    for i, rec in enumerate(frame_records):
        if i == 0:
            # Skip frame 0 for supervised learning (it is exact GT initialization)
            continue

        # Previous tracking box (during offline feature extraction on train/val,
        # use weighted average of previous frame tracker predictions to avoid test-like GT leakage)
        prev_rec = frame_records[i - 1]
        if i == 1:
            prev_box = list(prev_rec["gt_box"])
            prev_prev_box = list(prev_box)
        else:
            prev_outs = prev_rec["outputs"]
            prev_box = np.average(
                [prev_outs["CSRT"]["box_cwh"], prev_outs["TLD"]["box_cwh"], prev_outs["MIL"]["box_cwh"]],
                axis=0,
                weights=[
                    max(0.05, prev_outs["CSRT"]["confidence"]),
                    max(0.05, prev_outs["TLD"]["confidence"]),
                    max(0.05, prev_outs["MIL"]["confidence"]),
                ],
            ).tolist()
            if i >= 3:
                pp_outs = frame_records[i - 2]["outputs"]
                prev_prev_box = np.mean(
                    [pp_outs["CSRT"]["box_cwh"], pp_outs["TLD"]["box_cwh"], pp_outs["MIL"]["box_cwh"]],
                    axis=0,
                ).tolist()
            else:
                prev_prev_box = list(frame_records[0]["gt_box"])

        outs = rec["outputs"]
        if availability_mode == "all":
            avail = {name: 1.0 for name in config.ALL_BASE_TRACKERS}
            masked_outs = outs
        elif availability_mode == "kcf_only":
            avail = {"KCF": 1.0, "CSRT": 0.0, "TLD": 0.0, "MIL": 0.0}
            kcf_box = outs["KCF"]["box_cwh"]
            masked_outs = {
                "KCF": outs["KCF"],
                "CSRT": {"box_cwh": list(kcf_box), "confidence": 0.0, "success": False},
                "TLD": {"box_cwh": list(kcf_box), "confidence": 0.0, "success": False},
                "MIL": {"box_cwh": list(kcf_box), "confidence": 0.0, "success": False},
            }
        elif availability_mode == "kcf_csrt":
            avail = {"KCF": 1.0, "CSRT": 1.0, "TLD": 0.0, "MIL": 0.0}
            csrt_box = outs["CSRT"]["box_cwh"]
            masked_outs = {
                "KCF": outs["KCF"],
                "CSRT": outs["CSRT"],
                "TLD": {"box_cwh": list(csrt_box), "confidence": 0.0, "success": False},
                "MIL": {"box_cwh": list(csrt_box), "confidence": 0.0, "success": False},
            }
        else:
            raise ValueError(f"Unknown availability_mode: {availability_mode}")

        core_vec, ext_vec = build_frame_feature_vectors(
            tracker_outputs=masked_outs,
            availability=avail,
            prev_box=prev_box,
            prev_prev_box=prev_prev_box,
            img_quality=rec["quality"],
        )

        core_rows.append(core_vec)
        ext_rows.append(ext_vec)
        targets.append(rec["gt_box"])
        meta_rows.append({
            "sequence": seq_name,
            "split": split_name,
            "frame_idx": rec["frame_idx"],
            "avail_mode": availability_mode,
        })

    return core_rows, ext_rows, targets, meta_rows


def build_temporal_sequences(X_2d, y_2d, seq_ids, window_size=config.SEQUENCE_WINDOW_LENGTH):
    """
    Convert 2D per-frame features into 3D overlapping windows (N, window_size, F)
    grouped strictly by video sequence ID so windows never cross video boundaries.
    """
    X_seq = []
    y_seq = []
    seq_arr = np.asarray(seq_ids)

    for seq_name in np.unique(seq_arr):
        mask = seq_arr == seq_name
        X_one = X_2d[mask]
        y_one = y_2d[mask]
        if len(X_one) < 2:
            continue

        for end_idx in range(len(X_one)):
            start_idx = max(0, end_idx - window_size + 1)
            window = X_one[start_idx:end_idx + 1]
            # Pad leading steps with the earliest frame in the window if < window_size
            if len(window) < window_size:
                pad_count = window_size - len(window)
                pad_block = np.repeat(window[0:1], pad_count, axis=0)
                window = np.vstack([pad_block, window])
            X_seq.append(window)
            y_seq.append(y_one[end_idx])

    return np.asarray(X_seq, dtype=np.float32), np.asarray(y_seq, dtype=np.float32)


def extract_and_save_all_features(force_recompute=False):
    """
    Extract and save train/val/test features and train-only fitted scalers.
    """
    config.ensure_project_directories()
    out_npz = os.path.join(config.PROCESSED_DATA_DIR, "extracted_features.npz")
    if not force_recompute and os.path.exists(out_npz):
        print(f"[INFO] Found cached features at {out_npz}. Skipping extraction.")
        return out_npz

    manifest_path = os.path.join(config.PROCESSED_DATA_DIR, "dataset_manifest.json")
    splits_path = os.path.join(config.PROCESSED_DATA_DIR, "splits.json")
    with open(manifest_path, "r", encoding="utf-8") as f:
        sequences = json.load(f)
    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)

    split_lookup = {}
    for sp_name in ["train", "val", "test"]:
        for seq_name in splits[sp_name]:
            split_lookup[seq_name] = sp_name

    # Partial resume cache per sequence so interrupted runs do not restart from scratch
    seq_cache_dir = os.path.join(config.PROCESSED_DATA_DIR, "seq_tracker_cache")
    os.makedirs(seq_cache_dir, exist_ok=True)

    data_buckets = {
        "train": {"core": [], "ext": [], "y": [], "seq": []},
        "val": {"core": [], "ext": [], "y": [], "seq": []},
        "test": {"core": [], "ext": [], "y": [], "seq": []},
        "train_dyn": {"ext": [], "y": [], "seq": []},
        "val_dyn": {"ext": [], "y": [], "seq": []},
    }

    print(f"Running base trackers on {len(sequences)} sequences to extract features...")
    for seq in tqdm(sequences, desc="Feature Extraction"):
        seq_name = seq["name"]
        split_name = split_lookup[seq_name]
        cache_file = os.path.join(seq_cache_dir, f"{seq_name}.json")

        if os.path.exists(cache_file) and not force_recompute:
            with open(cache_file, "r", encoding="utf-8") as cf:
                records = json.load(cf)
        else:
            records = _extract_sequence_base_runs(seq)
            with open(cache_file, "w", encoding="utf-8") as cf:
                json.dump(records, cf)

        core_rows, ext_rows, targets, meta_rows = _records_to_rows(
            seq_name, split_name, records, availability_mode="all"
        )
        data_buckets[split_name]["core"].extend(core_rows)
        data_buckets[split_name]["ext"].extend(ext_rows)
        data_buckets[split_name]["y"].extend(targets)
        data_buckets[split_name]["seq"].extend([m["sequence"] for m in meta_rows])

        # Representative dynamic-availability patterns for adaptive models (train & val)
        if split_name in ("train", "val"):
            dyn_key = f"{split_name}_dyn"
            data_buckets[dyn_key]["ext"].extend(ext_rows)
            data_buckets[dyn_key]["y"].extend(targets)
            data_buckets[dyn_key]["seq"].extend([m["sequence"] for m in meta_rows])

            for mode in ["kcf_only", "kcf_csrt"]:
                _, m_ext, m_y, m_meta = _records_to_rows(
                    seq_name, split_name, records, availability_mode=mode
                )
                data_buckets[dyn_key]["ext"].extend(m_ext)
                data_buckets[dyn_key]["y"].extend(m_y)
                data_buckets[dyn_key]["seq"].extend(
                    [f"{m['sequence']}_{mode}" for m in m_meta]
                )

    # Convert to arrays
    X_train_core = np.asarray(data_buckets["train"]["core"], dtype=np.float32)
    X_val_core = np.asarray(data_buckets["val"]["core"], dtype=np.float32)
    X_test_core = np.asarray(data_buckets["test"]["core"], dtype=np.float32)

    X_train_ext = np.asarray(data_buckets["train"]["ext"], dtype=np.float32)
    X_val_ext = np.asarray(data_buckets["val"]["ext"], dtype=np.float32)
    X_test_ext = np.asarray(data_buckets["test"]["ext"], dtype=np.float32)

    X_train_dyn = np.asarray(data_buckets["train_dyn"]["ext"], dtype=np.float32)
    X_val_dyn = np.asarray(data_buckets["val_dyn"]["ext"], dtype=np.float32)

    y_train = np.asarray(data_buckets["train"]["y"], dtype=np.float32)
    y_val = np.asarray(data_buckets["val"]["y"], dtype=np.float32)
    y_test = np.asarray(data_buckets["test"]["y"], dtype=np.float32)
    y_train_dyn = np.asarray(data_buckets["train_dyn"]["y"], dtype=np.float32)
    y_val_dyn = np.asarray(data_buckets["val_dyn"]["y"], dtype=np.float32)

    # Fit feature scalers ONLY on training split
    core_scaler = StandardScaler().fit(X_train_core)
    ext_scaler = StandardScaler().fit(X_train_ext)
    dyn_scaler = StandardScaler().fit(X_train_dyn)

    joblib.dump(core_scaler, os.path.join(config.SAVED_MODELS_DIR, "core_scaler.joblib"))
    joblib.dump(ext_scaler, os.path.join(config.SAVED_MODELS_DIR, "ext_scaler.joblib"))
    joblib.dump(dyn_scaler, os.path.join(config.SAVED_MODELS_DIR, "dyn_scaler.joblib"))

    np.savez_compressed(
        out_npz,
        X_train_core=X_train_core,
        X_val_core=X_val_core,
        X_test_core=X_test_core,
        X_train_ext=X_train_ext,
        X_val_ext=X_val_ext,
        X_test_ext=X_test_ext,
        X_train_dyn=X_train_dyn,
        X_val_dyn=X_val_dyn,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        y_train_dyn=y_train_dyn,
        y_val_dyn=y_val_dyn,
        seq_train=np.asarray(data_buckets["train"]["seq"]),
        seq_val=np.asarray(data_buckets["val"]["seq"]),
        seq_test=np.asarray(data_buckets["test"]["seq"]),
        seq_train_dyn=np.asarray(data_buckets["train_dyn"]["seq"]),
        seq_val_dyn=np.asarray(data_buckets["val_dyn"]["seq"]),
    )

    # Save human-readable CSV sample of training features for inspection/report
    df_preview = pd.DataFrame(X_train_ext[:500], columns=EXTENDED_FEATURE_NAMES)
    for col_idx, t_name in enumerate(TARGET_NAMES):
        df_preview[t_name] = y_train[:500, col_idx]
    df_preview.to_csv(
        os.path.join(config.PROCESSED_DATA_DIR, "features_preview.csv"), index=False
    )

    print(
        f"[DONE] Saved extracted features: "
        f"Train={len(X_train_core)}, Val={len(X_val_core)}, Test={len(X_test_core)} frames."
    )
    return out_npz


def raw_to_relative_features(X_raw, feature_mode="core"):
    """
    Convert absolute pixel-coordinate features (19-D core or 40-D extended) into
    translation- and scale-invariant relative features w.r.t. the primary anchor box.

    Anchor selection:
      - Uses CSRT [0:4] when available (all core/extended frames, and dynamic frames where CSRT is active).
      - Falls back to KCF [19:23] in dynamic mode when CSRT is masked out (avail_csrt == 0).

    Returns:
      X_rel: np.ndarray of shape (N, D_rel), dtype float32
      anchor_boxes: np.ndarray of shape (N, 4) in [x_c, y_c, w, h] pixel coordinates
    """
    X = np.asarray(X_raw, dtype=np.float32)
    single = (X.ndim == 1)
    if single:
        X = X.reshape(1, -1)

    csrt = X[:, 0:4]
    cc = X[:, 4:5]
    tld = X[:, 5:9]
    tc = X[:, 9:10]
    mil = X[:, 10:14]
    mc = X[:, 14:15]
    prev = X[:, 15:19]

    if feature_mode != "core" and X.shape[1] >= 28:
        avail_csrt = X[:, 24:25]
        kcf = X[:, 19:23]
        anchor = np.where(avail_csrt > 0.5, csrt, kcf)
    else:
        anchor = csrt

    aw = np.maximum(anchor[:, 2:3], 4.0)
    ah = np.maximum(anchor[:, 3:4], 4.0)

    def _rel(box):
        return np.hstack([
            np.clip((box[:, 0:1] - anchor[:, 0:1]) / aw, -3.0, 3.0),
            np.clip((box[:, 1:2] - anchor[:, 1:2]) / ah, -3.0, 3.0),
            np.clip((box[:, 2:3] - aw) / aw, -1.0, 1.0),
            np.clip((box[:, 3:4] - ah) / ah, -1.0, 1.0),
        ])

    d_at = np.clip(np.hypot((tld[:, 0] - anchor[:, 0]) / aw[:, 0], (tld[:, 1] - anchor[:, 1]) / ah[:, 0])[:, None], 0.0, 5.0)
    d_am = np.clip(np.hypot((mil[:, 0] - anchor[:, 0]) / aw[:, 0], (mil[:, 1] - anchor[:, 1]) / ah[:, 0])[:, None], 0.0, 5.0)
    d_ap = np.clip(np.hypot((prev[:, 0] - anchor[:, 0]) / aw[:, 0], (prev[:, 1] - anchor[:, 1]) / ah[:, 0])[:, None], 0.0, 5.0)

    parts = [_rel(tld), _rel(mil), _rel(prev), cc, tc, mc, d_at, d_am, d_ap]

    if feature_mode != "core" and X.shape[1] >= 40:
        kcf = X[:, 19:23]
        kc = X[:, 23:24]
        avail = X[:, 24:28]
        vel_x = np.clip(X[:, 28:29] / aw, -2.0, 2.0)
        vel_y = np.clip(X[:, 29:30] / ah, -2.0, 2.0)
        dx = np.clip(X[:, 30:31] / aw, -2.0, 2.0)
        dy = np.clip(X[:, 31:32] / ah, -2.0, 2.0)
        dw = np.clip(X[:, 32:33] / aw, -1.0, 1.0)
        dh = np.clip(X[:, 33:34] / ah, -1.0, 1.0)
        aspect = np.clip(X[:, 35:36], 0.1, 10.0)
        agree = X[:, 36:37]
        mcons = X[:, 37:38]
        bright = X[:, 38:39] / 255.0
        blur = np.clip(X[:, 39:40] / 1000.0, 0.0, 5.0)
        parts.extend([_rel(kcf), kc, avail, vel_x, vel_y, dx, dy, dw, dh, aspect, agree, mcons, bright, blur])

    X_rel = np.hstack(parts).astype(np.float32)
    return X_rel, anchor.astype(np.float32)


def encode_relative_targets(y_raw, anchor_boxes):
    """Encode ground-truth boxes as bounded relative residuals w.r.t. anchor_boxes."""
    y = np.asarray(y_raw, dtype=np.float32)
    a = np.asarray(anchor_boxes, dtype=np.float32)
    aw = np.maximum(a[:, 2:3], 4.0)
    ah = np.maximum(a[:, 3:4], 4.0)
    return np.hstack([
        np.clip((y[:, 0:1] - a[:, 0:1]) / aw, -0.5, 0.5),
        np.clip((y[:, 1:2] - a[:, 1:2]) / ah, -0.5, 0.5),
        np.clip((y[:, 2:3] - aw) / aw, -0.3, 0.3),
        np.clip((y[:, 3:4] - ah) / ah, -0.3, 0.3),
    ]).astype(np.float32)


def decode_relative_predictions(pred_rel, anchor_boxes):
    """Decode relative residual predictions back to pixel [x_c, y_c, w, h] coordinates."""
    p = np.asarray(pred_rel, dtype=np.float32)
    a = np.asarray(anchor_boxes, dtype=np.float32)
    if p.ndim == 1:
        p = p.reshape(1, -1)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    aw = np.maximum(a[:, 2:3], 4.0)
    ah = np.maximum(a[:, 3:4], 4.0)
    return np.hstack([
        a[:, 0:1] + np.clip(p[:, 0:1], -0.5, 0.5) * aw,
        a[:, 1:2] + np.clip(p[:, 1:2], -0.5, 0.5) * ah,
        aw * (1.0 + np.clip(p[:, 2:3], -0.3, 0.3)),
        ah * (1.0 + np.clip(p[:, 3:4], -0.3, 0.3)),
    ]).astype(np.float32)


if __name__ == "__main__":
    extract_and_save_all_features()
