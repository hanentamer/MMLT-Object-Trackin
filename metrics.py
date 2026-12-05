"""
Bounding box conversion helpers and standard object tracking evaluation metrics.

All internal bounding boxes in this project use the consistent format:
    [x_center, y_center, width, height]

OTB ground-truth files normally store boxes as:
    [x_top_left, y_top_left, width, height]
"""

import numpy as np


def tlwh_to_cwh(box):
    """
    Convert a bounding box from [x_top_left, y_top_left, width, height]
    to [x_center, y_center, width, height].
    """
    x_tl, y_tl, w, h = [float(v) for v in box]
    x_center = x_tl + (w / 2.0)
    y_center = y_tl + (h / 2.0)
    return [x_center, y_center, w, h]


def cwh_to_tlwh(box):
    """
    Convert a bounding box from [x_center, y_center, width, height]
    to [x_top_left, y_top_left, width, height].
    """
    x_c, y_c, w, h = [float(v) for v in box]
    x_tl = x_c - (w / 2.0)
    y_tl = y_c - (h / 2.0)
    return [x_tl, y_tl, w, h]


def cwh_to_xyxy(box):
    """
    Convert [x_center, y_center, width, height] to [x1, y1, x2, y2].
    """
    x_c, y_c, w, h = [float(v) for v in box]
    x1 = x_c - (w / 2.0)
    y1 = y_c - (h / 2.0)
    x2 = x_c + (w / 2.0)
    y2 = y_c + (h / 2.0)
    return [x1, y1, x2, y2]


def compute_iou(box_a, box_b):
    """
    Compute Intersection over Union (IoU) between two boxes in [x_center, y_center, w, h].
    Returns a float in [0.0, 1.0].
    """
    ax1, ay1, ax2, ay2 = cwh_to_xyxy(box_a)
    bx1, by1, bx2, by2 = cwh_to_xyxy(box_b)

    # Check invalid or zero-area boxes
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    if area_a <= 0.0 or area_b <= 0.0:
        return 0.0

    # Compute intersection rectangle
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    union_area = area_a + area_b - inter_area
    if union_area <= 0.0:
        return 0.0

    return float(inter_area / union_area)


def compute_cle(pred_box, gt_box):
    """
    Compute Center Location Error (CLE) in pixels:
    Euclidean distance between predicted and ground truth box centers.
    """
    px, py = float(pred_box[0]), float(pred_box[1])
    gx, gy = float(gt_box[0]), float(gt_box[1])
    return float(np.sqrt((gx - px) ** 2 + (gy - py) ** 2))


def compute_sequence_metrics(pred_boxes, gt_boxes, failure_flags=None):
    """
    Compute standard tracking metrics for one sequence or a combined list of frames.

    Parameters:
        pred_boxes: list/array of [x_c, y_c, w, h]
        gt_boxes: list/array of [x_c, y_c, w, h]
        failure_flags: optional list of booleans where True means tracker failed

    Returns:
        dict with Average_IoU, OTE, RMSE_Center, RMSE_Box, Precision_20px,
        Success_0_5, Success_0_75, Success_AUC, Failure_Rate, and curve arrays.
    """
    pred_arr = np.asarray(pred_boxes, dtype=np.float64)
    gt_arr = np.asarray(gt_boxes, dtype=np.float64)

    if len(pred_arr) == 0 or len(pred_arr) != len(gt_arr):
        raise ValueError("pred_boxes and gt_boxes must be non-empty and equal length.")

    num_frames = len(gt_arr)
    ious = np.zeros(num_frames, dtype=np.float64)
    cles = np.zeros(num_frames, dtype=np.float64)

    for i in range(num_frames):
        ious[i] = compute_iou(pred_arr[i], gt_arr[i])
        cles[i] = compute_cle(pred_arr[i], gt_arr[i])

    # Object Tracking Error (OTE): mean Euclidean center error (Eq. 14 in paper)
    ote = float(np.mean(cles))

    # Standard RMSE on center distances and on all 4 box coordinates
    rmse_center = float(np.sqrt(np.mean(cles ** 2)))
    rmse_box = float(np.sqrt(np.mean((pred_arr - gt_arr) ** 2)))

    # Precision at 20-pixel threshold
    precision_20px = float(np.mean(cles <= 20.0))

    # Success rates at IoU thresholds 0.5 and 0.75
    success_0_5 = float(np.mean(ious >= 0.50))
    success_0_75 = float(np.mean(ious >= 0.75))

    # Standard OTB Success Plot curve (thresholds from 0.00 to 1.00) and AUC
    iou_thresholds = np.linspace(0.0, 1.0, 21)
    success_curve = [float(np.mean(ious >= t)) for t in iou_thresholds]
    success_auc = float(
        np.trapezoid(success_curve, iou_thresholds)
        if hasattr(np, "trapezoid")
        else np.trapz(success_curve, iou_thresholds)
    )

    # Precision Plot curve (center error thresholds 0 to 50 pixels)
    cle_thresholds = np.linspace(0.0, 50.0, 51)
    precision_curve = [float(np.mean(cles <= t)) for t in cle_thresholds]

    # Failure rate: either from explicit failure_flags or IoU == 0 frames
    if failure_flags is not None and len(failure_flags) == num_frames:
        failure_rate = float(np.mean(np.asarray(failure_flags, dtype=np.float64)))
    else:
        failure_rate = float(np.mean(ious <= 0.0))

    return {
        "Num_Frames": int(num_frames),
        "Average_IoU": float(np.mean(ious)),
        "OTE": ote,
        "RMSE_Center": rmse_center,
        "RMSE_Box": rmse_box,
        "Precision_20px": precision_20px,
        "Success_0_5": success_0_5,
        "Success_0_75": success_0_75,
        "Success_AUC": success_auc,
        "Failure_Rate": failure_rate,
        "ious": ious.tolist(),
        "cles": cles.tolist(),
        "iou_thresholds": iou_thresholds.tolist(),
        "success_curve": success_curve,
        "cle_thresholds": cle_thresholds.tolist(),
        "precision_curve": precision_curve,
    }


def compute_recovery_time(ious, iou_threshold=0.25):
    """
    Compute average recovery time (in frames) whenever IoU drops to 0 (lost)
    and later recovers above iou_threshold. Returns None if no failure/recovery occurred.
    """
    recovery_durations = []
    lost_start = None

    for idx, iou in enumerate(ious):
        if lost_start is None and iou <= 0.0:
            lost_start = idx
        elif lost_start is not None and iou >= iou_threshold:
            recovery_durations.append(idx - lost_start)
            lost_start = None

    if not recovery_durations:
        return None
    return float(np.mean(recovery_durations))
