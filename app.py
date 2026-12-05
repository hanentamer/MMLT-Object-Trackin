"""
Optimized Streamlit interface for object tracking with:
  1. Automatic Object Detection (cached YOLOv8n on Frame 1 only)
  2. Manual Target Selection (interactive mouse-drawn bounding box)
  3. Fast Mode (max 640px, aspect-ratio preserved) & Full Quality Mode
  4. Reliability checks (appearance, motion, size change, tracker agreement)
  5. Improved Dynamic Tracker Selection & Optional Identity-Preserving YOLO Verification
  6. Clear tracking statuses: Tracking, Low Confidence, Suspected Drift,
     Target Lost, Recovering, Recovered

All existing trained models, datasets, evaluation protocols, and results remain unchanged.

Run with:
    streamlit run app.py
"""

from collections import deque
import os
import tempfile
import time

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
from streamlit_drawable_canvas import st_canvas
from ultralytics import YOLO

import config
from extract_features import (
    build_frame_feature_vectors,
    compute_tracker_agreement,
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
from metrics import compute_iou, cwh_to_tlwh, tlwh_to_cwh
from run_tracking import (
    _predict_with_meta_bundle,
    _sanitize_box,
    load_meta_learner_bundle,
)
from trackers.base_trackers import (
    _compute_hsv_histogram,
    create_tracker_state,
    reinitialize_tracker_state,
    update_tracker_state,
)
from trackers.dynamic_selection import create_dynamic_tracker_pool

PRIORITY_CLASSES = [
    "Person",
    "Car",
    "Bicycle",
    "Motorcycle",
    "Bus",
    "Truck",
    "Dog",
    "Cat",
    "Sports ball",
]


@st.cache_resource
def load_yolo_model():
    """Load and cache lightweight pretrained YOLOv8n model."""
    weights_path = os.path.join(config.SAVED_MODELS_DIR, "yolov8n.pt")
    return YOLO(weights_path)


@st.cache_resource
def load_cached_meta_bundle(model_spec, feature_mode):
    """Load and cache trained meta-learner models so they are not reloaded on reruns."""
    return load_meta_learner_bundle(model_spec, feature_mode=feature_mode)


def get_searchable_class_list(yolo_model):
    """Build a sorted, searchable list of YOLO class names with common categories first."""
    all_names = [name.capitalize() for name in yolo_model.names.values()]
    remaining = sorted([n for n in all_names if n not in PRIORITY_CLASSES])
    return PRIORITY_CLASSES + remaining


def detect_objects_in_frame(frame_bgr, target_class_name, conf_threshold=0.25):
    """Run cached YOLOv8n on one frame and return detections matching target_class_name."""
    model = load_yolo_model()
    result = model(frame_bgr, conf=conf_threshold, verbose=False)[0]
    target_lower = target_class_name.strip().lower()
    img_h, img_w = frame_bgr.shape[:2]

    matches = []
    for box in result.boxes:
        cls_id = int(box.cls[0])
        cls_name = str(model.names[cls_id]).lower()
        if target_lower != "any" and cls_name != target_lower:
            continue

        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
        x1 = max(0.0, min(x1, img_w - 2.0))
        y1 = max(0.0, min(y1, img_h - 2.0))
        w = max(4.0, min(x2 - x1, img_w - x1))
        h = max(4.0, min(y2 - y1, img_h - y1))

        matches.append({
            "box_tlwh": [int(round(x1)), int(round(y1)), int(round(w)), int(round(h))],
            "box_cwh": tlwh_to_cwh([x1, y1, w, h]),
            "confidence": float(box.conf[0]),
            "class_name": model.names[cls_id].capitalize(),
        })

    matches.sort(key=lambda d: d["confidence"], reverse=True)
    return matches


def compute_display_size(img_w, img_h, max_width=640, max_height=480):
    """Calculate display dimensions preserving the original aspect ratio."""
    scale = min(max_width / max(1, img_w), max_height / max(1, img_h), 1.5)
    disp_w = max(100, int(round(img_w * scale)))
    disp_h = max(100, int(round(img_h * scale)))
    return disp_w, disp_h


def resize_frame_max_dim(frame_bgr, max_dim=640):
    """
    Resize frame so its longest side is at most max_dim while preserving aspect ratio.
    Returns (resized_frame_bgr, scale_factor).
    """
    img_h, img_w = frame_bgr.shape[:2]
    longest = max(img_h, img_w)
    if longest <= max_dim:
        return frame_bgr, 1.0
    scale = max_dim / float(longest)
    new_w = max(16, int(round(img_w * scale)))
    new_h = max(16, int(round(img_h * scale)))
    resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def scale_box_cwh(box_cwh, scale):
    """Rescale [x_center, y_center, width, height] by scale factor."""
    if abs(scale - 1.0) < 1e-6:
        return [float(v) for v in box_cwh]
    return [float(v) * scale for v in box_cwh]


def clip_box_cwh_to_frame(box_cwh, img_w, img_h):
    """Keep bounding box [x_center, y_center, w, h] strictly valid inside frame."""
    x_c, y_c, w, h = [float(v) for v in box_cwh]
    w = float(np.clip(w, 8.0, img_w * 0.98))
    h = float(np.clip(h, 8.0, img_h * 0.98))
    x_c = float(np.clip(x_c, w / 2.0, img_w - w / 2.0))
    y_c = float(np.clip(y_c, h / 2.0, img_h - h / 2.0))
    return [x_c, y_c, w, h]


def scale_canvas_box_to_original(rect_obj, disp_w, disp_h, orig_w, orig_h):
    """Convert canvas rectangle coordinates to original frame [x_tl, y_tl, w, h]."""
    if not rect_obj:
        return None

    raw_left = float(rect_obj.get("left", 0.0))
    raw_top = float(rect_obj.get("top", 0.0))
    raw_w = float(rect_obj.get("width", 0.0)) * float(rect_obj.get("scaleX", 1.0))
    raw_h = float(rect_obj.get("height", 0.0)) * float(rect_obj.get("scaleY", 1.0))

    scale_x = orig_w / float(disp_w)
    scale_y = orig_h / float(disp_h)

    x1 = max(0.0, raw_left * scale_x)
    y1 = max(0.0, raw_top * scale_y)
    x2 = min(float(orig_w), (raw_left + raw_w) * scale_x)
    y2 = min(float(orig_h), (raw_top + raw_h) * scale_y)

    box_w = int(round(x2 - x1))
    box_h = int(round(y2 - y1))
    if box_w < 8 or box_h < 8:
        return None

    return [int(round(x1)), int(round(y1)), box_w, box_h]


def compute_strict_reliability(
    frame_bgr,
    pred_box_cwh,
    prev_box_cwh,
    init_box_cwh,
    template_hist,
    active_boxes,
    tracker_success,
):
    """
    Compute a strict, honest tracking reliability score in [0.0, 1.0] without ground truth.

    Checks:
    1. Tracker update success flag
    2. Appearance similarity (clamped positive HSV histogram correlation, NOT (corr+1)/2)
    3. Motion consistency (penalizes abrupt jumps)
    4. Bounding box size stability vs initial/previous size
    5. Inter-tracker agreement (IoU across active trackers)
    """
    if not tracker_success or pred_box_cwh is None:
        return 0.0, 0.0, 0.0

    # 1. Strict appearance similarity: negative/zero correlation -> 0.0
    app_score = 0.0
    curr_hist = _compute_hsv_histogram(frame_bgr, pred_box_cwh)
    if template_hist is not None and curr_hist is not None:
        corr = cv2.compareHist(template_hist, curr_hist, cv2.HISTCMP_CORREL)
        app_score = float(np.clip(corr, 0.0, 1.0))

    # 2. Motion consistency
    motion_score = 1.0
    if prev_box_cwh is not None:
        dist = float(np.hypot(pred_box_cwh[0] - prev_box_cwh[0], pred_box_cwh[1] - prev_box_cwh[1]))
        diag = max(12.0, float(np.hypot(prev_box_cwh[2], prev_box_cwh[3])))
        motion_score = float(np.exp(-0.5 * (dist / (1.0 * diag)) ** 2))

    # 3. Size stability against initial box (detects background expansion)
    size_score = 1.0
    if init_box_cwh is not None:
        init_area = max(1.0, init_box_cwh[2] * init_box_cwh[3])
        curr_area = max(1.0, pred_box_cwh[2] * pred_box_cwh[3])
        ratio = max(curr_area / init_area, init_area / curr_area)
        if ratio > 2.2:
            size_score = float(np.clip(2.2 / ratio, 0.1, 1.0))

    # 4. Inter-tracker agreement
    agree_score = compute_tracker_agreement(active_boxes) if len(active_boxes) >= 2 else 1.0

    reliability = 0.45 * app_score + 0.20 * motion_score + 0.15 * size_score + 0.20 * agree_score
    return float(np.clip(reliability, 0.0, 1.0)), app_score, agree_score


def verify_target_with_yolo(
    frame_bgr,
    target_class_name,
    target_appearance,
    anchor_box_cwh,
):
    """
    Identity-preserving YOLO verification:
    Finds detections of target_class_name, compares each against the original
    target's HSV appearance and spatial proximity to anchor_box_cwh, and returns
    the best matching box ONLY if it reliably matches the original selected target.
    Prevents switching to a different nearby person.
    """
    if not target_class_name or target_appearance is None:
        return None, 0.0

    detections = detect_objects_in_frame(frame_bgr, target_class_name, conf_threshold=0.30)
    if not detections:
        return None, 0.0

    img_h, img_w = frame_bgr.shape[:2]
    frame_diag = max(20.0, float(np.hypot(img_w, img_h)))
    best_box = None
    best_score = 0.0

    for det in detections:
        cand_cwh = det["box_cwh"]
        cand_hist = _compute_hsv_histogram(frame_bgr, cand_cwh)
        if cand_hist is None or target_appearance["hist"] is None:
            continue

        # Appearance match against the original selected person
        app_corr = float(np.clip(cv2.compareHist(target_appearance["hist"], cand_hist, cv2.HISTCMP_CORREL), 0.0, 1.0))

        # Spatial proximity to expected location
        dist = float(np.hypot(cand_cwh[0] - anchor_box_cwh[0], cand_cwh[1] - anchor_box_cwh[1]))
        prox_score = float(np.exp(-0.5 * (dist / (0.25 * frame_diag)) ** 2))

        # Size compatibility
        cand_area = max(1.0, cand_cwh[2] * cand_cwh[3])
        anc_area = max(1.0, anchor_box_cwh[2] * anchor_box_cwh[3])
        size_ratio = max(cand_area / anc_area, anc_area / cand_area)
        if size_ratio > 3.0:
            continue

        identity_score = 0.55 * app_corr + 0.30 * prox_score + 0.15 * det["confidence"]
        if app_corr >= 0.35 and identity_score > best_score:
            best_score = identity_score
            best_box = cand_cwh

    if best_box is not None and best_score >= 0.48:
        return best_box, float(best_score)
    return None, float(best_score)


def step_reliable_trackers(
    dyn_mgr,
    frame_bgr,
    prev_reliable_box,
    init_box_cwh,
    target_appearance,
    frame_idx,
    use_dynamic_selection=True,
):
    """
    Improved tracker execution:
    - When use_dynamic_selection is False: runs CSRT, TLD, MIL on every frame.
    - When use_dynamic_selection is True: runs KCF first, computes strict reliability
      (appearance + motion + size), and immediately activates CSRT (and TLD+MIL)
      whenever KCF reliability drops below 0.62 or every 10 frames.
    - Re-initializes drifted/inactive trackers from prev_reliable_box.
    """
    pool = dyn_mgr["pool"]
    outputs = {}
    availability = {}
    active_list = []

    if not use_dynamic_selection:
        for name in config.CORE_BASE_TRACKERS:
            res = update_tracker_state(pool[name], frame_bgr)
            strict_c, _, _ = compute_strict_reliability(
                frame_bgr,
                res["box_cwh"],
                prev_reliable_box,
                init_box_cwh,
                target_appearance["hist"] if target_appearance else None,
                [res["box_cwh"]],
                res["success"],
            )
            res["confidence"] = strict_c
            outputs[name] = res
            availability[name] = 1.0
            active_list.append(name)
        outputs["KCF"] = {"box_cwh": list(prev_reliable_box), "success": False, "confidence": 0.0}
        availability["KCF"] = 0.0
        return outputs, availability, active_list

    # Dynamic mode: run KCF first
    kcf_state = pool["KCF"]
    if not kcf_state["active"]:
        reinitialize_tracker_state(kcf_state, frame_bgr, prev_reliable_box)
    kcf_res = update_tracker_state(kcf_state, frame_bgr)
    kcf_strict, _, _ = compute_strict_reliability(
        frame_bgr,
        kcf_res["box_cwh"],
        prev_reliable_box,
        init_box_cwh,
        target_appearance["hist"] if target_appearance else None,
        [kcf_res["box_cwh"]],
        kcf_res["success"],
    )
    kcf_res["confidence"] = kcf_strict
    outputs["KCF"] = kcf_res
    availability["KCF"] = 1.0
    active_list.append("KCF")

    is_periodic = (frame_idx % 10 == 0)
    kcf_unreliable = (not kcf_res["success"]) or (kcf_strict < 0.62)
    need_csrt = kcf_unreliable or is_periodic

    if need_csrt:
        csrt_state = pool["CSRT"]
        if not csrt_state["active"]:
            reinitialize_tracker_state(csrt_state, frame_bgr, prev_reliable_box)
        csrt_res = update_tracker_state(csrt_state, frame_bgr)
        csrt_strict, _, _ = compute_strict_reliability(
            frame_bgr,
            csrt_res["box_cwh"],
            prev_reliable_box,
            init_box_cwh,
            target_appearance["hist"] if target_appearance else None,
            [csrt_res["box_cwh"]],
            csrt_res["success"],
        )
        csrt_res["confidence"] = csrt_strict
        outputs["CSRT"] = csrt_res
        availability["CSRT"] = 1.0
        active_list.append("CSRT")

        # If CSRT is much more reliable than KCF, re-sync KCF to CSRT
        if csrt_res["success"] and csrt_strict > kcf_strict + 0.15:
            reinitialize_tracker_state(kcf_state, frame_bgr, csrt_res["box_cwh"])
    else:
        pool["CSRT"]["active"] = False
        outputs["CSRT"] = {"box_cwh": list(kcf_res["box_cwh"]), "success": False, "confidence": 0.0}
        availability["CSRT"] = 0.0

    need_backup = is_periodic or (
        need_csrt and (not outputs["CSRT"]["success"] or outputs["CSRT"]["confidence"] < 0.55)
    )
    for name in ["TLD", "MIL"]:
        if need_backup:
            st_obj = pool[name]
            if not st_obj["active"]:
                reinitialize_tracker_state(st_obj, frame_bgr, prev_reliable_box)
            res = update_tracker_state(st_obj, frame_bgr)
            res_strict, _, _ = compute_strict_reliability(
                frame_bgr,
                res["box_cwh"],
                prev_reliable_box,
                init_box_cwh,
                target_appearance["hist"] if target_appearance else None,
                [res["box_cwh"]],
                res["success"],
            )
            res["confidence"] = res_strict
            outputs[name] = res
            availability[name] = 1.0
            active_list.append(name)
        else:
            pool[name]["active"] = False
            fallback = outputs["CSRT"]["box_cwh"] if availability.get("CSRT", 0.0) > 0.5 else kcf_res["box_cwh"]
            outputs[name] = {"box_cwh": list(fallback), "success": False, "confidence": 0.0}
            availability[name] = 0.0

    return outputs, availability, active_list


def draw_numbered_detections(frame_bgr, detections, selected_idx):
    """Draw detected boxes on frame_bgr with numbers, class labels, and confidence."""
    vis = frame_bgr.copy()
    for idx, det in enumerate(detections):
        x, y, w, h = det["box_tlwh"]
        is_selected = (idx == selected_idx)
        color = (0, 255, 0) if is_selected else (0, 215, 255)
        thickness = 3 if is_selected else 2
        cv2.rectangle(vis, (x, y), (x + w, y + h), color, thickness)
        label = f"#{idx + 1} {det['class_name']} ({det['confidence']:.2f})"
        cv2.putText(vis, label, (x, max(18, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return vis


def draw_selected_target_preview(frame_bgr, box_tlwh, label_text="Selected Target"):
    """Draw a clean green bounding box around the selected target on frame_bgr."""
    vis = frame_bgr.copy()
    x, y, w, h = [int(round(v)) for v in box_tlwh]
    cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 3)
    cv2.putText(vis, label_text, (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return vis


def draw_live_overlay(frame_bgr, pred_box_cwh, model_name, frame_num, status, fps, confidence):
    """Draw predicted box and status HUD on the frame."""
    vis = frame_bgr.copy()
    px, py, pw, ph = [int(round(v)) for v in cwh_to_tlwh(pred_box_cwh)]

    if status in ("Tracking", "Init", "Recovered"):
        color = (0, 255, 0) if status != "Recovered" else (255, 0, 255)
    elif status in ("Low Confidence", "Recovering"):
        color = (0, 215, 255)
    else:
        color = (0, 69, 255)

    cv2.rectangle(vis, (px, py), (px + pw, py + ph), color, 2)
    cv2.rectangle(vis, (5, 5), (360, 78), (0, 0, 0), -1)
    cv2.putText(vis, f"Model: {model_name}", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
    cv2.putText(vis, f"Frame: {frame_num} | Status: {status}", (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 1)
    cv2.putText(vis, f"FPS: {fps:.1f} | Conf: {confidence:.2f}", (12, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 255, 180), 1)
    return vis


def _extract_uploaded_video_frames(uploaded_video):
    """Extract uploaded video frames once per file and cache in session_state."""
    file_sig = f"{uploaded_video.name}_{uploaded_video.size}"
    if st.session_state.get("video_sig") == file_sig:
        return

    temp_dir = tempfile.mkdtemp()
    video_path = os.path.join(temp_dir, uploaded_video.name)
    with open(video_path, "wb") as f:
        f.write(uploaded_video.read())

    cap = cv2.VideoCapture(video_path)
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if not video_fps or video_fps <= 1.0 or video_fps > 120.0:
        video_fps = 25.0

    frame_paths = []
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        fpath = os.path.join(temp_dir, f"frame_{idx:05d}.jpg")
        cv2.imwrite(fpath, frame)
        frame_paths.append(fpath)
        idx += 1
    cap.release()

    st.session_state["video_sig"] = file_sig
    st.session_state["temp_dir"] = temp_dir
    st.session_state["frame_paths"] = frame_paths
    st.session_state["video_fps"] = float(video_fps)
    st.session_state["yolo_cache"] = {}
    st.session_state["selected_box_tlwh"] = None
    st.session_state["selected_class_name"] = None
    st.session_state["selected_label"] = ""
    st.session_state["canvas_reset_id"] = st.session_state.get("canvas_reset_id", 0) + 1
    st.session_state["last_tracking_result"] = None
    st.session_state["last_tracked_video_bytes"] = None


def run_interactive_tracking(
    frame_paths,
    init_box_orig_cwh,
    target_class_name,
    model_choice,
    feature_mode,
    use_dynamic,
    use_kalman,
    use_preproc,
    use_redet,
    use_yolo_verify,
    fast_mode,
    frame_skip,
    out_video_path,
    video_fps,
    progress_bar,
    stats_placeholder,
    preview_placeholder,
):
    """
    Run object tracking with strict reliability checks, improved Dynamic Selection,
    meta-learner verification, and optional identity-preserving YOLO recovery.
    """
    timings = {
        "frame_io_sec": 0.0,
        "preprocess_sec": 0.0,
        "tracker_sec": 0.0,
        "feature_model_sec": 0.0,
        "yolo_verify_sec": 0.0,
        "postproc_video_sec": 0.0,
    }
    tracker_call_counts = {"KCF": 0, "CSRT": 0, "TLD": 0, "MIL": 0}
    status_counts = {
        "Tracking": 0,
        "Low Confidence": 0,
        "Suspected Drift": 0,
        "Target Lost": 0,
        "Recovering": 0,
        "Recovered": 0,
    }

    t_io = time.perf_counter()
    first_frame_orig = cv2.imread(frame_paths[0])
    timings["frame_io_sec"] += time.perf_counter() - t_io

    orig_h, orig_w = first_frame_orig.shape[:2]
    if fast_mode:
        first_frame_proc, scale = resize_frame_max_dim(first_frame_orig, max_dim=640)
    else:
        first_frame_proc, scale = first_frame_orig, 1.0

    proc_h, proc_w = first_frame_proc.shape[:2]
    init_proc_cwh = clip_box_cwh_to_frame(scale_box_cwh(init_box_orig_cwh, scale), proc_w, proc_h)

    is_base_only = model_choice.startswith("base:")
    bundle = None if is_base_only else load_cached_meta_bundle(model_choice, feature_mode)

    if use_preproc:
        t_p = time.perf_counter()
        first_frame_track = adaptive_preprocess_frame(first_frame_proc)[0]
        timings["preprocess_sec"] += time.perf_counter() - t_p
    else:
        first_frame_track = first_frame_proc

    target_appearance = extract_target_appearance(first_frame_proc, init_proc_cwh)

    if is_base_only:
        base_name = model_choice.split(":", 1)[1]
        base_state = create_tracker_state(base_name, first_frame_track, init_proc_cwh)
        dyn_mgr = None
    else:
        tracker_names = (
            config.ALL_BASE_TRACKERS
            if (use_dynamic or feature_mode != "core")
            else config.CORE_BASE_TRACKERS
        )
        dyn_mgr = create_dynamic_tracker_pool(first_frame_track, init_proc_cwh, tracker_names=tracker_names)
        base_state = None

    kf = create_kalman_filter(init_proc_cwh) if use_kalman else None

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(out_video_path, fourcc, video_fps, (orig_w, orig_h))

    vis0 = draw_live_overlay(
        first_frame_orig, init_box_orig_cwh, model_choice, 1, "Tracking", 0.0, 1.0
    )
    video_writer.write(vis0)

    total_frames = len(frame_paths)
    prev_box_proc = list(init_proc_cwh)
    prev_prev_box_proc = list(init_proc_cwh)
    prev_reliable_box = list(init_proc_cwh)
    last_orig_box = list(init_box_orig_cwh)
    last_conf = 1.0
    last_status = "Tracking"
    conf_history = [1.0]
    consecutive_low_conf = 0
    history_buffer = deque(maxlen=bundle["window_length"]) if bundle else None

    start_wall = time.perf_counter()
    preview_interval = max(1, total_frames // 25)
    processed_count = 1
    status_counts["Tracking"] += 1

    for f_idx in range(1, total_frames):
        if st.session_state.get("stop_requested", False):
            break

        t0 = time.perf_counter()
        frame_orig = cv2.imread(frame_paths[f_idx])
        timings["frame_io_sec"] += time.perf_counter() - t0
        if frame_orig is None:
            continue

        if frame_skip > 1 and (f_idx % frame_skip != 0):
            t_v = time.perf_counter()
            vis = draw_live_overlay(
                frame_orig,
                last_orig_box,
                model_choice,
                f_idx + 1,
                last_status,
                processed_count / max(1e-6, time.perf_counter() - start_wall),
                last_conf,
            )
            video_writer.write(vis)
            timings["postproc_video_sec"] += time.perf_counter() - t_v
            processed_count += 1
            continue

        frame_proc = (
            cv2.resize(frame_orig, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
            if scale != 1.0
            else frame_orig
        )

        # 1. Optional Adaptive Preprocessing
        t_p = time.perf_counter()
        if use_preproc:
            proc_track, _, img_quality = adaptive_preprocess_frame(frame_proc)
        else:
            proc_track = frame_proc
            img_quality = estimate_image_quality(frame_proc) if not is_base_only else None
        timings["preprocess_sec"] += time.perf_counter() - t_p

        # 2. Tracking + Meta-Learner Step
        if is_base_only:
            t_tr = time.perf_counter()
            res_one = update_tracker_state(base_state, proc_track)
            timings["tracker_sec"] += time.perf_counter() - t_tr
            tracker_call_counts[base_state["name"]] = tracker_call_counts.get(base_state["name"], 0) + 1

            cand_box = clip_box_cwh_to_frame(res_one["box_cwh"], proc_w, proc_h)
            rel_conf, app_sim, _ = compute_strict_reliability(
                proc_track,
                cand_box,
                prev_reliable_box,
                init_proc_cwh,
                target_appearance["hist"] if target_appearance else None,
                [cand_box],
                res_one["success"],
            )
            best_tracker_box = cand_box
            best_tracker_conf = rel_conf
            final_proc_box = cand_box
            agree_score = 1.0
            kf_pred_box = prev_reliable_box
        else:
            kf_pred_box = prev_reliable_box
            if use_kalman and kf is not None:
                kf_pred_box, _ = predict_kalman_box(kf)

            t_tr = time.perf_counter()
            tracker_outputs, availability, active_list = step_reliable_trackers(
                dyn_mgr,
                proc_track,
                prev_reliable_box=prev_reliable_box,
                init_box_cwh=init_proc_cwh,
                target_appearance=target_appearance,
                frame_idx=f_idx,
                use_dynamic_selection=use_dynamic,
            )
            timings["tracker_sec"] += time.perf_counter() - t_tr

            for t_name in active_list:
                tracker_call_counts[t_name] = tracker_call_counts.get(t_name, 0) + 1

            # Identify best active base tracker by strict confidence
            best_t_name = max(
                active_list, key=lambda n: tracker_outputs[n]["confidence"]
            )
            best_tracker_box = tracker_outputs[best_t_name]["box_cwh"]
            best_tracker_conf = tracker_outputs[best_t_name]["confidence"]
            active_boxes = [tracker_outputs[n]["box_cwh"] for n in active_list]

            # Always execute the selected meta-learner
            t_fm = time.perf_counter()
            core_vec, ext_vec = build_frame_feature_vectors(
                tracker_outputs=tracker_outputs,
                availability=availability,
                prev_box=prev_box_proc,
                prev_prev_box=prev_prev_box_proc,
                img_quality=img_quality,
            )
            raw_vec = np.asarray(core_vec if feature_mode == "core" else ext_vec, dtype=np.float32)
            rel_vec, anchor_box = raw_to_relative_features(raw_vec, feature_mode=feature_mode)
            scaled_vec = bundle["x_scaler"].transform(rel_vec)[0]
            pred_rel = _predict_with_meta_bundle(bundle, scaled_vec, history_buffer)
            meta_box = decode_relative_predictions(pred_rel, anchor_box[0])[0].tolist()
            timings["feature_model_sec"] += time.perf_counter() - t_fm

            meta_box = clip_box_cwh_to_frame(
                _sanitize_box(meta_box, proc_w, proc_h, prev_box_proc), proc_w, proc_h
            )

            # Anchor meta-learner if it diverges strongly from a high-confidence tracker (e.g. CSRT)
            meta_vs_best_iou = compute_iou(meta_box, best_tracker_box)
            if best_tracker_conf >= 0.55 and meta_vs_best_iou < 0.45:
                final_proc_box = [
                    0.35 * meta_box[k] + 0.65 * best_tracker_box[k] for k in range(4)
                ]
            else:
                final_proc_box = meta_box

            final_proc_box = clip_box_cwh_to_frame(final_proc_box, proc_w, proc_h)
            rel_conf, app_sim, agree_score = compute_strict_reliability(
                proc_track,
                final_proc_box,
                prev_reliable_box,
                init_proc_cwh,
                target_appearance["hist"] if target_appearance else None,
                active_boxes,
                best_tracker_conf > 0.15,
            )

        # Determine clear tracking status from strict reliability checks
        if rel_conf >= 0.58 and app_sim >= 0.35:
            status_label = "Tracking"
            consecutive_low_conf = 0
        elif rel_conf >= 0.42:
            status_label = "Low Confidence"
            consecutive_low_conf += 1
        elif rel_conf >= 0.25:
            status_label = "Suspected Drift"
            consecutive_low_conf += 1
        else:
            status_label = "Target Lost"
            consecutive_low_conf += 1

        # 3. Kalman Filter fusion (only update with reliable predictions)
        if use_kalman and kf is not None and not is_base_only:
            final_proc_box, kf_updated = update_kalman_filter(
                kf,
                measured_box_cwh=final_proc_box,
                confidence=rel_conf,
                min_confidence=0.48,
            )
            final_proc_box = clip_box_cwh_to_frame(final_proc_box, proc_w, proc_h)

        # 4. Optional Identity-Preserving YOLO Verification & Recovery
        need_yolo_check = use_yolo_verify and target_class_name and (
            (f_idx % 15 == 0) or (status_label in ("Suspected Drift", "Target Lost")) or (consecutive_low_conf >= 3)
        )
        if need_yolo_check:
            t_y = time.perf_counter()
            yolo_box, yolo_id_score = verify_target_with_yolo(
                frame_proc,
                target_class_name=target_class_name,
                target_appearance=target_appearance,
                anchor_box_cwh=kf_pred_box if use_kalman else prev_reliable_box,
            )
            timings["yolo_verify_sec"] += time.perf_counter() - t_y

            if yolo_box is not None:
                # Correct bounding box to match full body size & identity
                drift_iou = compute_iou(final_proc_box, yolo_box)
                if status_label != "Tracking" or drift_iou < 0.55:
                    final_proc_box = clip_box_cwh_to_frame(yolo_box, proc_w, proc_h)
                    rel_conf = max(rel_conf, yolo_id_score)
                    status_label = "Recovered" if status_label != "Tracking" else "Tracking"
                    consecutive_low_conf = 0
                    if is_base_only:
                        reinitialize_tracker_state(base_state, proc_track, final_proc_box)
                    else:
                        for t_state in dyn_mgr["pool"].values():
                            if t_state["active"]:
                                reinitialize_tracker_state(t_state, proc_track, final_proc_box)
                        if use_kalman and kf is not None:
                            update_kalman_filter(kf, final_proc_box, confidence=1.0, min_confidence=0.0)
            elif status_label in ("Suspected Drift", "Target Lost"):
                status_label = "Recovering"

        # 5. Appearance-based Template Re-detection fallback if still lost
        if use_redet and status_label in ("Target Lost", "Recovering") and consecutive_low_conf >= 3:
            redet_box, redet_score = redetect_target(
                frame_proc,
                target_appearance,
                search_center_cwh=kf_pred_box if use_kalman else prev_reliable_box,
                search_scale=3.5,
                min_combined_score=0.60,
            )
            if redet_box is not None:
                final_proc_box = clip_box_cwh_to_frame(redet_box, proc_w, proc_h)
                rel_conf = redet_score
                status_label = "Recovered"
                consecutive_low_conf = 0
                if is_base_only:
                    reinitialize_tracker_state(base_state, proc_track, final_proc_box)
                else:
                    for t_state in dyn_mgr["pool"].values():
                        if t_state["active"]:
                            reinitialize_tracker_state(t_state, proc_track, final_proc_box)
                    if use_kalman and kf is not None:
                        update_kalman_filter(kf, final_proc_box, confidence=1.0, min_confidence=0.0)

        if status_label in ("Tracking", "Recovered"):
            prev_reliable_box = list(final_proc_box)

        prev_prev_box_proc = list(prev_box_proc)
        prev_box_proc = list(final_proc_box)
        if dyn_mgr is not None:
            dyn_mgr["last_best_box"] = list(final_proc_box)

        last_orig_box = clip_box_cwh_to_frame(scale_box_cwh(final_proc_box, 1.0 / scale), orig_w, orig_h)
        last_conf = rel_conf
        last_status = status_label
        conf_history.append(rel_conf)
        status_counts[status_label] = status_counts.get(status_label, 0) + 1
        processed_count += 1

        t_vid = time.perf_counter()
        elapsed_total = max(1e-6, time.perf_counter() - start_wall)
        curr_fps = processed_count / elapsed_total
        vis = draw_live_overlay(
            frame_orig, last_orig_box, model_choice, f_idx + 1, status_label, curr_fps, rel_conf
        )
        video_writer.write(vis)
        timings["postproc_video_sec"] += time.perf_counter() - t_vid

        if f_idx % preview_interval == 0 or f_idx == total_frames - 1:
            pct = int(round((processed_count / total_frames) * 100))
            eta_sec = (total_frames - processed_count) / max(0.1, curr_fps)
            progress_bar.progress(min(100, pct), text=f"Tracking: {processed_count}/{total_frames} ({pct}%) | Status: {status_label}")
            stats_placeholder.markdown(
                f"**Processed:** {processed_count} / {total_frames} ({pct}%) | "
                f"**Current FPS:** {curr_fps:.2f} | "
                f"**Elapsed:** {elapsed_total:.1f}s | "
                f"**ETA:** {eta_sec:.1f}s"
            )
            preview_rgb = cv2.cvtColor(resize_frame_max_dim(vis, max_dim=560)[0], cv2.COLOR_BGR2RGB)
            preview_placeholder.image(preview_rgb, caption=f"Live Preview (Frame {f_idx + 1} - {status_label})")

    video_writer.release()
    total_wall = max(1e-6, time.perf_counter() - start_wall)

    return {
        "processed_frames": processed_count,
        "total_frames": total_frames,
        "fps": processed_count / total_wall,
        "elapsed_sec": total_wall,
        "avg_confidence": float(np.mean(conf_history)),
        "status_counts": status_counts,
        "timings": timings,
        "tracker_call_counts": tracker_call_counts,
        "stopped_early": bool(st.session_state.get("stop_requested", False)),
    }


# ----------------------------------------------------------------------
# Main Streamlit App
# ----------------------------------------------------------------------
st.set_page_config(page_title="MMLT Object Tracking Lab", layout="wide")
st.title("Efficient Meta-Learning Object Tracking (MMLT Reproduction & Improvements)")

if "selection_mode" not in st.session_state:
    st.session_state["selection_mode"] = "Automatic Object Detection"
if "canvas_reset_id" not in st.session_state:
    st.session_state["canvas_reset_id"] = 0
if "stop_requested" not in st.session_state:
    st.session_state["stop_requested"] = False

tab_track, tab_results = st.tabs(["Run Object Tracking", "Experimental Results"])

with tab_track:
    uploaded_video = st.file_uploader(
        "1. Upload a video file (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"]
    )

    if uploaded_video is not None:
        _extract_uploaded_video_frames(uploaded_video)
        frame_paths = st.session_state.get("frame_paths", [])

        if not frame_paths:
            st.error("Could not read frames from the uploaded video.")
        else:
            first_img = cv2.imread(frame_paths[0])
            img_h, img_w = first_img.shape[:2]
            disp_w, disp_h = compute_display_size(img_w, img_h)
            st.caption(
                f"Loaded **{len(frame_paths)}** frames | Original Resolution: {img_w} x {img_h} "
                f"| Video FPS: {st.session_state.get('video_fps', 25.0):.1f}"
            )

            col_left, col_right = st.columns([1.2, 1.0])

            with col_left:
                st.subheader("2. Select Initial Target (Frame 1)")
                mode = st.radio(
                    "Target Selection Mode",
                    ["Automatic Object Detection", "Manual Selection"],
                    key="selection_mode",
                    horizontal=True,
                )

                if mode == "Automatic Object Detection":
                    yolo_model = load_yolo_model()
                    class_options = get_searchable_class_list(yolo_model)
                    chosen_class = st.selectbox(
                        "Search and select object category",
                        options=class_options,
                        index=0,
                    )

                    yolo_cache = st.session_state.setdefault("yolo_cache", {})
                    if chosen_class not in yolo_cache:
                        yolo_cache[chosen_class] = detect_objects_in_frame(first_img, chosen_class)
                    detections = yolo_cache[chosen_class]

                    if len(detections) == 0:
                        st.session_state["selected_box_tlwh"] = None
                        st.session_state["selected_class_name"] = None
                        st.session_state["selected_label"] = ""
                        st.warning(
                            f"No **{chosen_class}** detected in the first frame. "
                            "Try another category or switch to Manual Selection."
                        )
                        st.image(
                            cv2.cvtColor(first_img, cv2.COLOR_BGR2RGB),
                            caption="First Frame (No matching detections)",
                            width=disp_w,
                        )
                        if st.button("Switch to Manual Selection"):
                            st.session_state["selection_mode"] = "Manual Selection"
                            st.rerun()

                    elif len(detections) == 1:
                        det = detections[0]
                        st.session_state["selected_box_tlwh"] = det["box_tlwh"]
                        st.session_state["selected_class_name"] = det["class_name"]
                        st.session_state["selected_label"] = f"{det['class_name']} ({det['confidence']:.2f})"
                        st.success(f"Automatically selected **{det['class_name']}** (Confidence: {det['confidence']:.2f})")
                        annotated = draw_numbered_detections(first_img, detections, selected_idx=0)
                        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Detected Target (Green = Selected)", width=disp_w)

                    else:
                        options_labels = [
                            f"Object #{i + 1} - {d['class_name']} (Conf: {d['confidence']:.2f})"
                            for i, d in enumerate(detections)
                        ]
                        chosen_label = st.selectbox(
                            f"Multiple {chosen_class} objects detected - select target number:",
                            options=options_labels,
                        )
                        selected_idx = options_labels.index(chosen_label)
                        det = detections[selected_idx]
                        st.session_state["selected_box_tlwh"] = det["box_tlwh"]
                        st.session_state["selected_class_name"] = det["class_name"]
                        st.session_state["selected_label"] = f"#{selected_idx + 1} {det['class_name']} ({det['confidence']:.2f})"
                        annotated = draw_numbered_detections(first_img, detections, selected_idx)
                        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Numbered Detections (Green = Selected Target)", width=disp_w)

                else:
                    st.write("Click, hold, drag, and release on the image to draw a green target box.")
                    if st.button("Clear Selection"):
                        st.session_state["selected_box_tlwh"] = None
                        st.session_state["selected_class_name"] = None
                        st.session_state["selected_label"] = ""
                        st.session_state["canvas_reset_id"] += 1
                        st.rerun()

                    rgb_resized = cv2.cvtColor(cv2.resize(first_img, (disp_w, disp_h)), cv2.COLOR_BGR2RGB)
                    pil_bg = Image.fromarray(rgb_resized)

                    canvas_result = st_canvas(
                        fill_color="rgba(0, 255, 0, 0.15)",
                        stroke_width=2,
                        stroke_color="#00FF00",
                        background_image=pil_bg,
                        update_streamlit=True,
                        height=disp_h,
                        width=disp_w,
                        drawing_mode="rect",
                        key=f"manual_canvas_{st.session_state['video_sig']}_{st.session_state['canvas_reset_id']}",
                    )

                    if canvas_result.json_data is not None:
                        objects = canvas_result.json_data.get("objects", [])
                        if objects:
                            scaled_box = scale_canvas_box_to_original(objects[-1], disp_w, disp_h, img_w, img_h)
                            if scaled_box is not None:
                                st.session_state["selected_box_tlwh"] = scaled_box
                                st.session_state["selected_class_name"] = None
                                st.session_state["selected_label"] = "Manual Target"
                            else:
                                st.session_state["selected_box_tlwh"] = None
                                st.warning("Drawn box is too small or invalid. Please draw a larger rectangle.")

                    if st.session_state.get("selected_box_tlwh") is not None:
                        preview_img = draw_selected_target_preview(
                            first_img, st.session_state["selected_box_tlwh"], label_text="Selected Target"
                        )
                        st.image(cv2.cvtColor(preview_img, cv2.COLOR_BGR2RGB), caption="Selected Target Preview", width=disp_w)

            with col_right:
                st.subheader("3. Speed & Model Settings")
                speed_mode = st.radio(
                    "Processing Mode",
                    ["Fast Mode (Max 640px)", "Full Quality Mode (Original Resolution)"],
                    index=0,
                    horizontal=True,
                )
                fast_mode = speed_mode.startswith("Fast Mode")

                frame_skip = st.selectbox(
                    "Frame Skipping (Optional Speedup)",
                    options=[1, 2, 3, 4],
                    index=0,
                    format_func=lambda n: "No skipping (every frame)" if n == 1 else f"Process every {n} frames",
                )

                model_choice = st.selectbox(
                    "Tracking Model",
                    [
                        "xgboost",
                        "lightgbm",
                        "decision_tree",
                        "gru",
                        "base:CSRT",
                        "base:TLD",
                        "base:MIL",
                        "base:KCF",
                    ],
                )
                use_dynamic = st.checkbox("Enable Dynamic Tracker Selection (KCF fast path)", value=True)
                use_kalman = st.checkbox("Enable Kalman Filter", value=True)
                use_preproc = st.checkbox("Enable Adaptive Image Preprocessing", value=False)
                use_redet = st.checkbox("Enable Appearance-based Re-detection", value=True)
                use_yolo_verify = st.checkbox(
                    "Enable YOLO Identity-Preserving Target Verification (Demo Recovery)",
                    value=True,
                )

                selected_box = st.session_state.get("selected_box_tlwh")
                if selected_box is not None:
                    st.info(f"Target ready: **{st.session_state.get('selected_label', 'Target')}** | Box = {selected_box}")
                else:
                    st.warning("Select or draw a valid target bounding box before running tracking.")

                btn_col1, btn_col2 = st.columns(2)
                start_clicked = btn_col1.button("Run Tracking", type="primary", disabled=(selected_box is None))
                if btn_col2.button("Stop Tracking"):
                    st.session_state["stop_requested"] = True

                if start_clicked:
                    st.session_state["stop_requested"] = False
                    out_video_path = os.path.join(st.session_state["temp_dir"], "tracked_output.mp4")
                    init_cwh = tlwh_to_cwh(selected_box)
                    feat_mode = "dynamic" if use_dynamic else "core"

                    progress_bar = st.progress(0, text="Starting tracking...")
                    stats_placeholder = st.empty()
                    preview_placeholder = st.empty()

                    res = run_interactive_tracking(
                        frame_paths=frame_paths,
                        init_box_orig_cwh=init_cwh,
                        target_class_name=st.session_state.get("selected_class_name"),
                        model_choice=model_choice,
                        feature_mode=feat_mode,
                        use_dynamic=use_dynamic,
                        use_kalman=use_kalman,
                        use_preproc=use_preproc,
                        use_redet=use_redet,
                        use_yolo_verify=use_yolo_verify,
                        fast_mode=fast_mode,
                        frame_skip=frame_skip,
                        out_video_path=out_video_path,
                        video_fps=st.session_state.get("video_fps", 25.0),
                        progress_bar=progress_bar,
                        stats_placeholder=stats_placeholder,
                        preview_placeholder=preview_placeholder,
                    )

                    st.session_state["last_tracking_result"] = res
                    st.session_state["last_model_choice"] = model_choice
                    if os.path.exists(out_video_path):
                        with open(out_video_path, "rb") as vf:
                            st.session_state["last_tracked_video_bytes"] = vf.read()

                if st.session_state.get("last_tracking_result") is not None:
                    res = st.session_state["last_tracking_result"]
                    sc = res["status_counts"]
                    total_tracked = max(1, sum(sc.values()))
                    reliable_pct = (sc.get("Tracking", 0) + sc.get("Recovered", 0)) / total_tracked
                    drift_pct = (sc.get("Low Confidence", 0) + sc.get("Suspected Drift", 0)) / total_tracked
                    lost_pct = (sc.get("Target Lost", 0) + sc.get("Recovering", 0)) / total_tracked

                    status_msg = "Stopped early!" if res.get("stopped_early") else "Tracking finished!"
                    st.success(
                        f"{status_msg} Processed **{res['processed_frames']}/{res['total_frames']}** frames "
                        f"in **{res['elapsed_sec']:.2f}s** | Speed: **{res['fps']:.2f} FPS** | "
                        f"Avg Internal Confidence: **{res['avg_confidence']:.2f}**"
                    )
                    st.caption(
                        f"Internal Reliability Breakdown (unannotated video, no ground truth IoU): "
                        f"Tracking/Recovered={reliable_pct:.1%} | Low Conf/Drift={drift_pct:.1%} | Lost/Recovering={lost_pct:.1%}"
                    )

                    with st.expander("Performance & Reliability Details", expanded=False):
                        timings = res["timings"]
                        total_t = max(1e-6, sum(timings.values()))
                        timing_rows = [
                            {"Stage": "Base Trackers (OpenCV)", "Time (s)": round(timings["tracker_sec"], 3), "Share (%)": round(100 * timings["tracker_sec"] / total_t, 1)},
                            {"Stage": "Frame I/O (Read/Resize)", "Time (s)": round(timings["frame_io_sec"], 3), "Share (%)": round(100 * timings["frame_io_sec"] / total_t, 1)},
                            {"Stage": "Feature Extraction & Meta-Learner", "Time (s)": round(timings["feature_model_sec"], 3), "Share (%)": round(100 * timings["feature_model_sec"] / total_t, 1)},
                            {"Stage": "YOLO Verification", "Time (s)": round(timings["yolo_verify_sec"], 3), "Share (%)": round(100 * timings["yolo_verify_sec"] / total_t, 1)},
                            {"Stage": "Kalman / Re-detect / Video Write", "Time (s)": round(timings["postproc_video_sec"], 3), "Share (%)": round(100 * timings["postproc_video_sec"] / total_t, 1)},
                            {"Stage": "Adaptive Preprocessing", "Time (s)": round(timings["preprocess_sec"], 3), "Share (%)": round(100 * timings["preprocess_sec"] / total_t, 1)},
                        ]
                        st.dataframe(pd.DataFrame(timing_rows), use_container_width=True)
                        st.write("**Tracker Executions:**", res["tracker_call_counts"])
                        st.write("**Status Counts:**", res["status_counts"])

                    video_bytes = st.session_state.get("last_tracked_video_bytes")
                    if video_bytes:
                        st.video(video_bytes)
                        used_model = st.session_state.get("last_model_choice", model_choice)
                        st.download_button(
                            "Download Processed Video",
                            data=video_bytes,
                            file_name=f"tracked_{used_model.replace(':', '_')}.mp4",
                            mime="video/mp4",
                        )

with tab_results:
    st.subheader("Local Experimental Comparison (OTB-50 Held-Out Test Split)")
    comp_csv = os.path.join(config.RESULTS_DIR, "all_experiments_comparison.csv")
    paper_csv = os.path.join(config.RESULTS_DIR, "paper_reference_otb50.csv")

    if os.path.exists(comp_csv):
        st.dataframe(pd.read_csv(comp_csv), use_container_width=True)
    else:
        st.info("Run `python run_experiments.py` first to generate experimental results.")

    if os.path.exists(paper_csv):
        st.subheader("Published Paper Reference Numbers (Das et al., 2025)")
        st.dataframe(pd.read_csv(paper_csv), use_container_width=True)

    if os.path.isdir(config.FIGURES_DIR):
        fig_files = sorted([f for f in os.listdir(config.FIGURES_DIR) if f.endswith(".png")])
        if fig_files:
            st.subheader("Generated Plots")
            for fig_name in fig_files:
                st.image(os.path.join(config.FIGURES_DIR, fig_name), caption=fig_name)
