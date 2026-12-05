"""
Optional adaptive image preprocessing for challenging lighting and blur conditions.

Design:
- Estimates image brightness and blur level (Laplacian variance) first.
- Applies enhancement ONLY when needed (avoids unnecessary overhead on clean frames):
    - Very dark or uneven lighting -> CLAHE on L channel (LAB color space) + Gamma correction
    - High-frequency sensor noise / mild grain -> gentle 3x3 Gaussian smoothing
"""

import cv2
import numpy as np


def estimate_image_quality(frame_bgr):
    """
    Compute simple brightness (0..255) and sharpness/blur score (Laplacian variance).
    """
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return {
        "brightness": brightness,
        "contrast": contrast,
        "blur_score": blur_score,
    }


def apply_gamma_correction(frame_bgr, gamma=1.0):
    """Apply fast lookup-table gamma correction to a BGR image."""
    if abs(gamma - 1.0) < 1e-2:
        return frame_bgr
    inv_gamma = 1.0 / gamma
    table = np.array(
        [((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8
    )
    return cv2.LUT(frame_bgr, table)


def apply_clahe(frame_bgr, clip_limit=2.0, tile_grid_size=(8, 8)):
    """Apply CLAHE contrast enhancement on the luminance (L) channel only."""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_ch)
    merged = cv2.merge((l_enhanced, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def adaptive_preprocess_frame(
    frame_bgr,
    low_brightness_thresh=80.0,
    high_brightness_thresh=195.0,
    low_contrast_thresh=38.0,
    high_noise_laplacian_thresh=1800.0,
):
    """
    Conditionally enhance a frame based on estimated brightness, contrast, and noise/blur.
    Returns (processed_frame_bgr, applied_ops_list, quality_dict).
    """
    quality = estimate_image_quality(frame_bgr)
    out = frame_bgr
    applied = []

    brightness = quality["brightness"]
    contrast = quality["contrast"]
    blur_score = quality["blur_score"]

    # Low-light boost with gamma
    if brightness < low_brightness_thresh:
        out = apply_gamma_correction(out, gamma=1.35)
        applied.append("gamma_brighten")
    elif brightness > high_brightness_thresh:
        out = apply_gamma_correction(out, gamma=0.80)
        applied.append("gamma_darken")

    # Low contrast or challenging lighting -> CLAHE
    if contrast < low_contrast_thresh or brightness < low_brightness_thresh:
        out = apply_clahe(out, clip_limit=2.0)
        applied.append("clahe")

    # Excessive high-frequency noise -> gentle Gaussian smoothing
    if blur_score > high_noise_laplacian_thresh:
        out = cv2.GaussianBlur(out, (3, 3), 0)
        applied.append("gaussian_blur")

    return out, applied, quality
