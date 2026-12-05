"""
Unified online object tracking pipeline supporting independent ablation toggles:
  Input Frame
    -> Optional Adaptive Image Preprocessing (CLAHE / Gamma / Gaussian)
    -> Dynamic Tracker Selection (or full CSRT + TLD + MIL)
    -> Feature Extraction
    -> Selected Meta-Learner (DT, XGBoost, LightGBM, CatBoost, GRU, LSTM)
    -> Optional Kalman Filter (motion prediction & confidence-gated update)
    -> Optional Appearance-based Re-detection (long occlusion recovery)
    -> Final Predicted Bounding Box [x_center, y_center, width, height]

Initializes trackers ONLY from frame 0's ground truth box.
Never uses ground truth from subsequent frames for prediction, confidence, or updates.
"""

import os
import time
from collections import deque

import cv2
import joblib
import numpy as np
import psutil

import config
from extract_features import (
    build_frame_feature_vectors,
    decode_relative_predictions,
    raw_to_relative_features,
)
from improvements.kalman_filter import (
    create_kalman_filter,
    predict_kalman_box,
    update_kalman_filter,
)
from improvements.preprocessing import adaptive_preprocess_frame, estimate_image_quality
from improvements.redetection import extract_target_appearance, redetect_target
from metrics import cwh_to_tlwh
from models.decision_tree import load_decision_tree, predict_decision_tree
from models.gru_model import load_gru, predict_gru
from models.lightgbm_model import load_lightgbm, predict_lightgbm
from models.xgboost_model import load_xgboost, predict_xgboost
from trackers.base_trackers import reinitialize_tracker_state, run_single_tracker_on_sequence
from trackers.dynamic_selection import create_dynamic_tracker_pool, step_dynamic_trackers


def load_meta_learner_bundle(model_name, feature_mode="core"):
    """Load a trained meta-learner, its input scaler, and optional RNN target scaler."""
    name = model_name.lower().strip()

    if feature_mode == "core":
        x_scaler_path = os.path.join(config.SAVED_MODELS_DIR, "core_scaler.joblib")
    elif feature_mode == "extended":
        x_scaler_path = os.path.join(config.SAVED_MODELS_DIR, "ext_scaler.joblib")
    elif feature_mode == "dynamic":
        x_scaler_path = os.path.join(config.SAVED_MODELS_DIR, "dyn_scaler.joblib")
    else:
        raise ValueError(f"Unknown feature_mode: {feature_mode}")

    x_scaler = joblib.load(x_scaler_path)
    y_scaler = None
    window_length = config.SEQUENCE_WINDOW_LENGTH

    if name == "decision_tree":
        model_path = os.path.join(config.SAVED_MODELS_DIR, f"decision_tree_{feature_mode}.joblib")
        model = load_decision_tree(model_path)
    elif name == "xgboost":
        model_path = os.path.join(config.SAVED_MODELS_DIR, f"xgboost_{feature_mode}.joblib")
        model = load_xgboost(model_path)
    elif name == "lightgbm":
        model_path = os.path.join(config.SAVED_MODELS_DIR, f"lightgbm_{feature_mode}.joblib")
        model = load_lightgbm(model_path)
    elif name == "gru":
        model_path = os.path.join(config.SAVED_MODELS_DIR, f"gru_{feature_mode}.pt")
        model, meta = load_gru(model_path)
        y_scaler = joblib.load(
            os.path.join(config.SAVED_MODELS_DIR, f"target_scaler_{feature_mode}.joblib")
        )
        window_length = meta.get("window_length", config.SEQUENCE_WINDOW_LENGTH)
    else:
        raise ValueError(f"Unsupported meta-learner: {model_name}")

    model_size_mb = os.path.getsize(model_path) / (1024.0 * 1024.0)
    return {
        "name": name,
        "model": model,
        "x_scaler": x_scaler,
        "y_scaler": y_scaler,
        "feature_mode": feature_mode,
        "window_length": window_length,
        "model_size_mb": model_size_mb,
    }


def _predict_with_meta_bundle(bundle, feature_vec_scaled, history_buffer):
    """Run one-step inference with the selected meta-learner."""
    name = bundle["name"]
    model = bundle["model"]

    if name == "decision_tree":
        return predict_decision_tree(model, feature_vec_scaled.reshape(1, -1))[0].tolist()
    elif name == "xgboost":
        return predict_xgboost(model, feature_vec_scaled.reshape(1, -1))[0].tolist()
    elif name == "lightgbm":
        return predict_lightgbm(model, feature_vec_scaled.reshape(1, -1))[0].tolist()
    elif name == "gru":
        history_buffer.append(feature_vec_scaled)
        seq_list = list(history_buffer)
        while len(seq_list) < bundle["window_length"]:
            seq_list.insert(0, seq_list[0])
        seq_arr = np.asarray([seq_list], dtype=np.float32)
        pred_norm = predict_gru(model, seq_arr)
        pred_raw = bundle["y_scaler"].inverse_transform(pred_norm)[0]
        return pred_raw.tolist()

    raise ValueError(f"Unknown model name: {name}")


def _sanitize_box(box_cwh, img_w, img_h, fallback_box):
    """Ensure predicted bounding box has positive size and reasonable values."""
    if box_cwh is None or any(np.isnan(v) or np.isinf(v) for v in box_cwh):
        return list(fallback_box)
    x, y, w, h = [float(v) for v in box_cwh]
    w = float(np.clip(w, 4.0, img_w * 1.5))
    h = float(np.clip(h, 4.0, img_h * 1.5))
    x = float(np.clip(x, -0.2 * img_w, 1.2 * img_w))
    y = float(np.clip(y, -0.2 * img_h, 1.2 * img_h))
    return [x, y, w, h]


def run_pipeline_on_sequence(
    image_paths,
    init_box_cwh,
    model_spec="decision_tree",
    feature_mode="core",
    use_dynamic_selection=False,
    use_kalman=False,
    use_preprocessing=False,
    use_redetection=False,
    bundle=None,
    save_video_path=None,
    gt_boxes_for_video=None,
    display_name=None,
):
    """
    Run end-to-end online tracking on a list of frame paths.

    model_spec:
        - 'base:CSRT', 'base:TLD', 'base:MIL', 'base:KCF'
        - 'decision_tree', 'xgboost', 'lightgbm', 'catboost', 'gru', 'lstm'
    """
    process = psutil.Process(os.getpid())
    cpu_samples = []
    ram_samples_mb = []
    # Prime CPU measurement
    process.cpu_percent(interval=None)

    if model_spec.startswith("base:"):
        tracker_name = model_spec.split(":", 1)[1]
        t_res = run_single_tracker_on_sequence(tracker_name, image_paths, init_box_cwh)
        ram_mb = process.memory_info().rss / (1024.0 * 1024.0)
        cpu_pct = process.cpu_percent(interval=None)
        t_res["avg_cpu_percent"] = float(cpu_pct)
        t_res["avg_ram_mb"] = float(ram_mb)
        t_res["model_size_mb"] = 0.0
        t_res["statuses"] = ["Lost" if f else "Tracking" for f in t_res["failures"]]
        return t_res

    if bundle is None:
        bundle = load_meta_learner_bundle(model_spec, feature_mode=feature_mode)

    first_frame_raw = cv2.imread(image_paths[0])
    if first_frame_raw is None:
        raise FileNotFoundError(f"Could not read frame 0: {image_paths[0]}")

    img_h, img_w = first_frame_raw.shape[:2]
    first_frame = (
        adaptive_preprocess_frame(first_frame_raw)[0]
        if use_preprocessing
        else first_frame_raw
    )

    tracker_names = config.ALL_BASE_TRACKERS if (use_dynamic_selection or feature_mode != "core") else config.CORE_BASE_TRACKERS
    dyn_mgr = create_dynamic_tracker_pool(first_frame, init_box_cwh, tracker_names=tracker_names)
    kf = create_kalman_filter(init_box_cwh) if use_kalman else None
    target_appearance = extract_target_appearance(first_frame_raw, init_box_cwh) if use_redetection else None

    video_writer = None
    if save_video_path is not None:
        os.makedirs(os.path.dirname(save_video_path), exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(save_video_path, fourcc, 20.0, (img_w, img_h))

    pred_boxes = [list(init_box_cwh)]
    confidences = [1.0]
    failures = [False]
    statuses = ["Init"]

    prev_box = list(init_box_cwh)
    prev_prev_box = list(init_box_cwh)
    history_buffer = deque(maxlen=bundle["window_length"])
    consecutive_low_conf = 0
    total_time_sec = 0.0

    # Write frame 0 if recording video
    if video_writer is not None:
        vis = _draw_tracking_overlay(
            first_frame_raw,
            pred_box_cwh=init_box_cwh,
            gt_box_cwh=gt_boxes_for_video[0] if gt_boxes_for_video is not None else None,
            model_name=display_name or model_spec,
            frame_num=1,
            status="Init",
            fps=0.0,
            confidence=1.0,
        )
        video_writer.write(vis)

    for f_idx in range(1, len(image_paths)):
        frame_raw = cv2.imread(image_paths[f_idx])
        if frame_raw is None:
            pred_boxes.append(list(prev_box))
            confidences.append(0.0)
            failures.append(True)
            statuses.append("Corrupted")
            continue

        t0 = time.perf_counter()

        # 1. Optional Adaptive Image Preprocessing
        if use_preprocessing:
            proc_frame, _, img_quality = adaptive_preprocess_frame(frame_raw)
        else:
            proc_frame = frame_raw
            img_quality = estimate_image_quality(frame_raw)

        # 2. Kalman prediction prior to tracker measurement
        kf_pred_box = None
        if use_kalman and kf is not None:
            kf_pred_box, _ = predict_kalman_box(kf)

        # 3. Dynamic or Full Base Tracker execution
        step_res = step_dynamic_trackers(
            dyn_mgr,
            proc_frame,
            prev_output_box=prev_box,
            use_dynamic_selection=use_dynamic_selection,
        )
        tracker_outputs = step_res["outputs"]
        availability = step_res["availability"]

        # Estimate combined confidence from active trackers
        active_confs = [
            tracker_outputs[name]["confidence"]
            for name in step_res["active_trackers"]
            if name in tracker_outputs
        ]
        mean_conf = float(np.mean(active_confs)) if active_confs else 0.0
        max_conf = float(np.max(active_confs)) if active_confs else 0.0

        # 4. Feature vector construction
        core_vec, ext_vec = build_frame_feature_vectors(
            tracker_outputs=tracker_outputs,
            availability=availability,
            prev_box=prev_box,
            prev_prev_box=prev_prev_box,
            img_quality=img_quality,
        )
        raw_vec = np.asarray(
            core_vec if feature_mode == "core" else ext_vec, dtype=np.float32
        )
        rel_vec, anchor_box = raw_to_relative_features(raw_vec, feature_mode=feature_mode)
        scaled_vec = bundle["x_scaler"].transform(rel_vec)[0]

        # 5. Meta-learner prediction (relative residual decoded w.r.t. anchor)
        pred_rel = _predict_with_meta_bundle(bundle, scaled_vec, history_buffer)
        meta_box = decode_relative_predictions(pred_rel, anchor_box[0])[0].tolist()
        meta_box = _sanitize_box(meta_box, img_w, img_h, prev_box)

        final_box = meta_box
        status_label = "Tracking"
        is_failed = max_conf < 0.25

        # 6. Kalman Filter fusion / short-occlusion smoothing
        if use_kalman and kf is not None:
            final_box, kf_updated = update_kalman_filter(
                kf,
                measured_box_cwh=meta_box,
                confidence=max_conf,
                min_confidence=config.LOW_CONFIDENCE_THRESHOLD,
            )
            if not kf_updated:
                status_label = "Kalman Coasting"

        # 7. Appearance-based Re-detection for prolonged tracking failures
        if max_conf < config.LOW_CONFIDENCE_THRESHOLD:
            consecutive_low_conf += 1
        else:
            consecutive_low_conf = 0

        if use_redetection and consecutive_low_conf >= 4:
            search_anchor = kf_pred_box if kf_pred_box is not None else prev_box
            redet_box, redet_score = redetect_target(
                frame_raw,
                target_appearance,
                search_center_cwh=search_anchor,
                search_scale=3.5,
                min_combined_score=0.58,
            )
            if redet_box is not None:
                final_box = redet_box
                mean_conf = redet_score
                is_failed = False
                consecutive_low_conf = 0
                status_label = "Recovered"
                # Re-initialize trackers and Kalman filter at recovered location
                for t_name, t_state in dyn_mgr["pool"].items():
                    if t_state["active"]:
                        reinitialize_tracker_state(t_state, proc_frame, final_box)
                if use_kalman and kf is not None:
                    update_kalman_filter(kf, final_box, confidence=1.0, min_confidence=0.0)
            else:
                status_label = "Occluded/Lost"

        elapsed = max(1e-6, time.perf_counter() - t0)
        total_time_sec += elapsed
        inst_fps = 1.0 / elapsed

        # Sample CPU and RAM periodically to avoid psutil overhead distorting FPS
        if f_idx % 10 == 0 or f_idx == len(image_paths) - 1:
            cpu_samples.append(process.cpu_percent(interval=None))
            ram_samples_mb.append(process.memory_info().rss / (1024.0 * 1024.0))

        prev_prev_box = list(prev_box)
        prev_box = list(final_box)
        dyn_mgr["last_best_box"] = list(final_box)

        pred_boxes.append(final_box)
        confidences.append(mean_conf)
        failures.append(is_failed)
        statuses.append(status_label)

        if video_writer is not None:
            vis = _draw_tracking_overlay(
                frame_raw,
                pred_box_cwh=final_box,
                gt_box_cwh=gt_boxes_for_video[f_idx] if gt_boxes_for_video is not None else None,
                model_name=display_name or model_spec,
                frame_num=f_idx + 1,
                status=status_label,
                fps=inst_fps,
                confidence=mean_conf,
            )
            video_writer.write(vis)

    if video_writer is not None:
        video_writer.release()

    num_frames = len(image_paths)
    avg_fps = num_frames / max(1e-6, total_time_sec)
    avg_latency_ms = (total_time_sec / max(1, num_frames)) * 1000.0

    return {
        "pred_boxes": pred_boxes,
        "confidences": confidences,
        "failures": failures,
        "statuses": statuses,
        "total_time_sec": total_time_sec,
        "fps": avg_fps,
        "avg_latency_ms": avg_latency_ms,
        "avg_cpu_percent": float(np.mean(cpu_samples)) if cpu_samples else 0.0,
        "avg_ram_mb": float(np.mean(ram_samples_mb)) if ram_samples_mb else 0.0,
        "model_size_mb": bundle["model_size_mb"],
        "activation_log": dyn_mgr["activation_log"],
    }


def _draw_tracking_overlay(
    frame_bgr,
    pred_box_cwh,
    gt_box_cwh,
    model_name,
    frame_num,
    status,
    fps,
    confidence,
):
    """Draw predicted box, GT box (evaluation visualization only), and HUD stats."""
    vis = frame_bgr.copy()
    if gt_box_cwh is not None:
        gx, gy, gw, gh = [int(round(v)) for v in cwh_to_tlwh(gt_box_cwh)]
        cv2.rectangle(vis, (gx, gy), (gx + gw, gy + gh), (0, 255, 0), 2)

    px, py, pw, ph = [int(round(v)) for v in cwh_to_tlwh(pred_box_cwh)]
    color = (0, 165, 255) if status in ("Kalman Coasting", "Occluded/Lost") else (255, 80, 0)
    if status == "Recovered":
        color = (255, 0, 255)
    cv2.rectangle(vis, (px, py), (px + pw, py + ph), color, 2)

    cv2.rectangle(vis, (5, 5), (340, 90), (0, 0, 0), -1)
    cv2.putText(vis, f"Model: {model_name}", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
    cv2.putText(vis, f"Frame: {frame_num} | Status: {status}", (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 255), 1)
    cv2.putText(vis, f"FPS: {fps:.1f} | Conf: {confidence:.2f}", (12, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 255, 180), 1)
    cv2.putText(vis, "Green=GT  Blue/Orange=Pred", (12, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 200, 200), 1)
    return vis
