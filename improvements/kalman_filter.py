"""
Constant-velocity Kalman Filter for bounding box motion prediction and smoothing.

State vector (6D):
    [x_center, y_center, width, height, vx, vy]
Measurement vector (4D):
    [x_center, y_center, width, height]

Features:
- Estimates target position and velocity (vx, vy).
- Predicts next bounding box during short occlusions or tracker failures.
- Confidence-gated updates: only updates the filter state with reliable
  measurements (never updates with failed/unreliable predictions).
"""

import cv2
import numpy as np


def create_kalman_filter(initial_box_cwh):
    """
    Create and initialize an OpenCV KalmanFilter for [x, y, w, h, vx, vy].
    """
    kf = cv2.KalmanFilter(6, 4)

    # State transition matrix (dt = 1 frame)
    kf.transitionMatrix = np.array([
        [1, 0, 0, 0, 1, 0],
        [0, 1, 0, 0, 0, 1],
        [0, 0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 1],
    ], dtype=np.float32)

    # Measurement matrix observes [x, y, w, h]
    kf.measurementMatrix = np.array([
        [1, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0, 0],
    ], dtype=np.float32)

    # Process noise covariance (position/size vs velocity)
    kf.processNoiseCov = np.diag([1.0, 1.0, 0.5, 0.5, 4.0, 4.0]).astype(np.float32) * 0.05

    # Measurement noise covariance
    kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * 0.5

    # Initial posterior error covariance
    kf.errorCovPost = np.eye(6, dtype=np.float32) * 1.0

    # Set initial state from frame-0 box with zero initial velocity
    x, y, w, h = [float(v) for v in initial_box_cwh]
    kf.statePost = np.array([[x], [y], [w], [h], [0.0], [0.0]], dtype=np.float32)
    kf.statePre = kf.statePost.copy()
    return kf


def predict_kalman_box(kf):
    """
    Predict the next [x_center, y_center, width, height] and velocity [vx, vy].
    Returns (predicted_box_cwh, (vx, vy)).
    """
    pred = kf.predict().flatten()
    box = [
        float(pred[0]),
        float(pred[1]),
        max(2.0, float(pred[2])),
        max(2.0, float(pred[3])),
    ]
    velocity = (float(pred[4]), float(pred[5]))
    return box, velocity


def update_kalman_filter(kf, measured_box_cwh, confidence, min_confidence=0.45):
    """
    Update the Kalman Filter only if the measurement is reliable.
    If confidence < min_confidence, skip measurement update so predicted
    motion carries the target smoothly through short occlusions.

    Returns (final_box_cwh, updated_bool).
    """
    if measured_box_cwh is None or confidence < min_confidence:
        # Rely on prediction without corrupting Kalman state
        state = kf.statePre.flatten()
        box = [
            float(state[0]),
            float(state[1]),
            max(2.0, float(state[2])),
            max(2.0, float(state[3])),
        ]
        return box, False

    measurement = np.array([
        [float(measured_box_cwh[0])],
        [float(measured_box_cwh[1])],
        [max(2.0, float(measured_box_cwh[2]))],
        [max(2.0, float(measured_box_cwh[3]))],
    ], dtype=np.float32)

    corrected = kf.correct(measurement).flatten()
    box = [
        float(corrected[0]),
        float(corrected[1]),
        max(2.0, float(corrected[2])),
        max(2.0, float(corrected[3])),
    ]
    return box, True
