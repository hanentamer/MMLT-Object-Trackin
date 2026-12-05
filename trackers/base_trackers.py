"""
Base OpenCV object trackers: CSRT, TLD, MIL, and KCF.

Features:
- Explicit OpenCV 4.x / legacy namespace compatibility check (never silently replaces trackers).
- Handles OpenCV API difference where main-namespace init() returns None vs legacy init() returning True.
- Consistent internal bounding box format: [x_center, y_center, width, height].
- Leak-free confidence score estimation using:
    1) Tracker update success flag
    2) Appearance similarity (normalized histogram correlation against initial target patch)
    3) Motion consistency (center shift relative to target size)
  (Never uses test ground truth.)
- Measures processing time and FPS per frame.
"""

import time

import cv2
import numpy as np

from metrics import cwh_to_tlwh, tlwh_to_cwh


def _create_opencv_tracker(tracker_name):
    """
    Create an OpenCV tracker instance explicitly by name.
    Raises RuntimeError if the exact requested tracker is unavailable.
    """
    name = tracker_name.upper().strip()

    if name == "CSRT":
        if hasattr(cv2, "TrackerCSRT_create"):
            return cv2.TrackerCSRT_create()
        if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerCSRT_create"):
            return cv2.legacy.TrackerCSRT_create()
    elif name == "MIL":
        if hasattr(cv2, "TrackerMIL_create"):
            return cv2.TrackerMIL_create()
        if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerMIL_create"):
            return cv2.legacy.TrackerMIL_create()
    elif name == "KCF":
        if hasattr(cv2, "TrackerKCF_create"):
            return cv2.TrackerKCF_create()
        if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerKCF_create"):
            return cv2.legacy.TrackerKCF_create()
    elif name == "TLD":
        if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerTLD_create"):
            return cv2.legacy.TrackerTLD_create()
        if hasattr(cv2, "TrackerTLD_create"):
            return cv2.TrackerTLD_create()
    else:
        raise ValueError(f"Unsupported tracker name: {tracker_name}")

    raise RuntimeError(
        f"Requested OpenCV tracker '{name}' is not available in OpenCV {cv2.__version__}. "
        "Make sure opencv-contrib-python is installed."
    )


def _clip_tlwh_to_frame(box_tlwh, frame_shape):
    """Clip [x_tl, y_tl, w, h] safely inside image boundaries with margin for OpenCV ROIs."""
    img_h, img_w = frame_shape[:2]
    x, y, w, h = [int(round(v)) for v in box_tlwh]
    x = max(0, min(x, max(0, img_w - 5)))
    y = max(0, min(y, max(0, img_h - 5)))
    w = max(4, min(w, max(4, img_w - x - 1)))
    h = max(4, min(h, max(4, img_h - y - 1)))
    return (x, y, w, h)


def _compute_hsv_histogram(frame_bgr, box_cwh):
    """Compute a normalized HSV color histogram inside box_cwh for appearance similarity."""
    tlwh = cwh_to_tlwh(box_cwh)
    x, y, w, h = _clip_tlwh_to_frame(tlwh, frame_bgr.shape)
    patch = frame_bgr[y:y + h, x:x + w]
    if patch.size == 0:
        return None
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    return hist


def estimate_tracker_confidence(
    frame_bgr,
    pred_box_cwh,
    prev_box_cwh,
    template_hist,
    success_flag,
):
    """
    Estimate a numerical tracking confidence in [0.0, 1.0] without using ground truth.

    Combines:
    - Tracking success boolean from OpenCV
    - Appearance histogram correlation against frame-0 target template
    - Motion consistency (penalizes sudden jumps larger than object diagonal)
    """
    if not success_flag or pred_box_cwh is None:
        return 0.0

    _, _, w, h = pred_box_cwh
    if w <= 1.0 or h <= 1.0:
        return 0.0

    # 1) Appearance similarity score in [0, 1] (only positive correlation counts)
    app_score = 0.35
    curr_hist = _compute_hsv_histogram(frame_bgr, pred_box_cwh)
    if template_hist is not None and curr_hist is not None:
        corr = cv2.compareHist(template_hist, curr_hist, cv2.HISTCMP_CORREL)
        app_score = float(np.clip(corr, 0.0, 1.0))

    # 2) Motion consistency score in [0, 1]
    motion_score = 1.0
    if prev_box_cwh is not None:
        dx = pred_box_cwh[0] - prev_box_cwh[0]
        dy = pred_box_cwh[1] - prev_box_cwh[1]
        dist = float(np.hypot(dx, dy))
        diag = max(10.0, float(np.hypot(prev_box_cwh[2], prev_box_cwh[3])))
        motion_score = float(np.exp(-0.5 * (dist / (1.5 * diag)) ** 2))

        prev_area = max(1.0, prev_box_cwh[2] * prev_box_cwh[3])
        curr_area = max(1.0, w * h)
        scale_ratio = max(curr_area / prev_area, prev_area / curr_area)
        if scale_ratio > 2.5:
            motion_score *= 0.5

    confidence = app_score * (0.6 + 0.4 * motion_score)
    return float(np.clip(confidence, 0.0, 1.0))


def create_tracker_state(tracker_name, first_frame, init_box_cwh):
    """
    Initialize a single OpenCV tracker and return a simple state dictionary.
    """
    tracker = _create_opencv_tracker(tracker_name)
    init_tlwh = _clip_tlwh_to_frame(cwh_to_tlwh(init_box_cwh), first_frame.shape)

    t0 = time.perf_counter()
    init_ret = tracker.init(first_frame, init_tlwh)
    elapsed = time.perf_counter() - t0

    # In OpenCV 4.x main namespace, init() returns None on success; legacy returns True
    if init_ret is False:
        raise RuntimeError(f"Failed to initialize tracker {tracker_name}.")

    template_hist = _compute_hsv_histogram(first_frame, init_box_cwh)
    return {
        "name": tracker_name.upper(),
        "tracker": tracker,
        "template_hist": template_hist,
        "last_box_cwh": [float(v) for v in init_box_cwh],
        "active": True,
        "init_time_sec": elapsed,
    }


def reinitialize_tracker_state(state, frame, box_cwh):
    """Re-create and re-initialize an OpenCV tracker at box_cwh on frame."""
    tracker = _create_opencv_tracker(state["name"])
    tlwh = _clip_tlwh_to_frame(cwh_to_tlwh(box_cwh), frame.shape)
    try:
        init_ret = tracker.init(frame, tlwh)
    except cv2.error:
        state["active"] = False
        return state
    if init_ret is False:
        state["active"] = False
        return state
    state["tracker"] = tracker
    state["last_box_cwh"] = [float(v) for v in box_cwh]
    state["active"] = True
    return state


def update_tracker_state(state, frame):
    """
    Run one frame update for a single tracker state.

    Returns a dict:
        box_cwh: [x_center, y_center, w, h]
        success: bool
        confidence: float in [0, 1]
        latency_sec: float
        fps: float
    """
    t0 = time.perf_counter()
    ok, raw_tlwh = state["tracker"].update(frame)
    latency_sec = max(1e-6, time.perf_counter() - t0)

    img_h, img_w = frame.shape[:2]
    valid = bool(ok) and raw_tlwh[2] > 1.0 and raw_tlwh[3] > 1.0

    if valid:
        pred_cwh = tlwh_to_cwh(raw_tlwh)
        if (
            pred_cwh[0] < -0.25 * img_w
            or pred_cwh[0] > 1.25 * img_w
            or pred_cwh[1] < -0.25 * img_h
            or pred_cwh[1] > 1.25 * img_h
        ):
            valid = False

    if valid:
        conf = estimate_tracker_confidence(
            frame_bgr=frame,
            pred_box_cwh=pred_cwh,
            prev_box_cwh=state["last_box_cwh"],
            template_hist=state["template_hist"],
            success_flag=True,
        )
        state["last_box_cwh"] = pred_cwh
    else:
        pred_cwh = list(state["last_box_cwh"])
        conf = 0.0

    return {
        "box_cwh": pred_cwh,
        "success": valid,
        "confidence": conf,
        "latency_sec": latency_sec,
        "fps": 1.0 / latency_sec,
    }


def run_single_tracker_on_sequence(tracker_name, image_paths, init_box_cwh):
    """
    Evaluate a single OpenCV base tracker across an entire video sequence.
    Initialized ONLY from frame 0's ground truth box.
    """
    first_frame = cv2.imread(image_paths[0])
    if first_frame is None:
        raise FileNotFoundError(f"Could not read first frame: {image_paths[0]}")

    state = create_tracker_state(tracker_name, first_frame, init_box_cwh)

    pred_boxes = [list(init_box_cwh)]
    confidences = [1.0]
    failures = [False]
    total_time = state["init_time_sec"]

    for img_path in image_paths[1:]:
        frame = cv2.imread(img_path)
        if frame is None:
            pred_boxes.append(list(state["last_box_cwh"]))
            confidences.append(0.0)
            failures.append(True)
            continue

        result = update_tracker_state(state, frame)
        pred_boxes.append(result["box_cwh"])
        confidences.append(result["confidence"])
        failures.append(not result["success"])
        total_time += result["latency_sec"]

    num_frames = len(image_paths)
    avg_fps = num_frames / max(1e-6, total_time)
    avg_latency_ms = (total_time / max(1, num_frames)) * 1000.0

    return {
        "pred_boxes": pred_boxes,
        "confidences": confidences,
        "failures": failures,
        "total_time_sec": total_time,
        "fps": avg_fps,
        "avg_latency_ms": avg_latency_ms,
    }
