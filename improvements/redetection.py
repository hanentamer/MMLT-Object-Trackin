"""
Appearance-based target re-detection for recovery after long occlusions or tracking loss.

Design:
- Stores the original target appearance template (patch + HSV histogram) from frame 0
  (or high-confidence frames).
- When tracking fails for consecutive frames, searches a local/expanded window around
  the last predicted location using normalized template matching (TM_CCOEFF_NORMED)
  combined with HSV histogram correlation to verify it matches the original target
  rather than picking any random nearby object.
"""

import cv2
import numpy as np

from metrics import cwh_to_tlwh, tlwh_to_cwh


def _clip_box_tlwh(box_tlwh, frame_shape):
    img_h, img_w = frame_shape[:2]
    x, y, w, h = [int(round(v)) for v in box_tlwh]
    x = max(0, min(x, img_w - 2))
    y = max(0, min(y, img_h - 2))
    w = max(4, min(w, img_w - x))
    h = max(4, min(h, img_h - y))
    return x, y, w, h


def extract_target_appearance(frame_bgr, box_cwh):
    """
    Extract the target BGR patch and normalized HSV histogram for later re-detection.
    """
    x, y, w, h = _clip_box_tlwh(cwh_to_tlwh(box_cwh), frame_bgr.shape)
    patch = frame_bgr[y:y + h, x:x + w].copy()
    if patch.size == 0:
        return None

    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)

    return {
        "patch": patch,
        "hist": hist,
        "width": w,
        "height": h,
    }


def redetect_target(
    frame_bgr,
    target_appearance,
    search_center_cwh,
    search_scale=3.0,
    min_combined_score=0.55,
):
    """
    Search an expanded region around search_center_cwh for the original target.

    Returns:
        (recovered_box_cwh, score) if a confident match is found, else (None, best_score).
    """
    if target_appearance is None or target_appearance["patch"] is None:
        return None, 0.0

    template = target_appearance["patch"]
    tmpl_h, tmpl_w = template.shape[:2]
    img_h, img_w = frame_bgr.shape[:2]

    if tmpl_h >= img_h or tmpl_w >= img_w or tmpl_h < 4 or tmpl_w < 4:
        return None, 0.0

    cx, cy = float(search_center_cwh[0]), float(search_center_cwh[1])
    search_w = max(tmpl_w * 2, int(round(tmpl_w * search_scale)))
    search_h = max(tmpl_h * 2, int(round(tmpl_h * search_scale)))

    sx1 = max(0, int(round(cx - search_w / 2.0)))
    sy1 = max(0, int(round(cy - search_h / 2.0)))
    sx2 = min(img_w, sx1 + search_w)
    sy2 = min(img_h, sy1 + search_h)

    roi = frame_bgr[sy1:sy2, sx1:sx2]
    if roi.shape[0] <= tmpl_h or roi.shape[1] <= tmpl_w:
        # Fallback to full-frame search if ROI is too tight
        sx1, sy1 = 0, 0
        roi = frame_bgr

    # Template matching score map
    res = cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)

    cand_x = sx1 + max_loc[0]
    cand_y = sy1 + max_loc[1]
    cand_patch = frame_bgr[cand_y:cand_y + tmpl_h, cand_x:cand_x + tmpl_w]
    if cand_patch.size == 0:
        return None, 0.0

    # Verify candidate using HSV color histogram similarity
    hsv_cand = cv2.cvtColor(cand_patch, cv2.COLOR_BGR2HSV)
    cand_hist = cv2.calcHist([hsv_cand], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(cand_hist, cand_hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    hist_corr = cv2.compareHist(target_appearance["hist"], cand_hist, cv2.HISTCMP_CORREL)
    hist_score = float(np.clip((hist_corr + 1.0) / 2.0, 0.0, 1.0))

    tmpl_score = float(np.clip((max_val + 1.0) / 2.0, 0.0, 1.0))
    combined_score = 0.65 * tmpl_score + 0.35 * hist_score

    if combined_score >= min_combined_score:
        recovered_cwh = tlwh_to_cwh([cand_x, cand_y, tmpl_w, tmpl_h])
        return recovered_cwh, float(combined_score)

    return None, float(combined_score)
