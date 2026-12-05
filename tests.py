"""
Basic unit tests for bounding box conversions, IoU, dataset splitting,
tracker initialization, improvements, and meta-learner model output shapes.
"""

import numpy as np

from improvements.kalman_filter import create_kalman_filter, predict_kalman_box, update_kalman_filter
from improvements.preprocessing import adaptive_preprocess_frame
from improvements.redetection import extract_target_appearance, redetect_target
from metrics import compute_cle, compute_iou, cwh_to_tlwh, tlwh_to_cwh
from prepare_dataset import create_sequence_splits
from trackers.base_trackers import create_tracker_state, update_tracker_state
from trackers.dynamic_selection import create_dynamic_tracker_pool, step_dynamic_trackers


def test_bbox_conversions():
    tlwh = [100.0, 50.0, 40.0, 80.0]
    cwh = tlwh_to_cwh(tlwh)
    assert np.allclose(cwh, [120.0, 90.0, 40.0, 80.0])
    back = cwh_to_tlwh(cwh)
    assert np.allclose(back, tlwh)


def test_iou_and_cle():
    box = [100.0, 100.0, 40.0, 40.0]
    assert abs(compute_iou(box, box) - 1.0) < 1e-6
    assert abs(compute_cle(box, box)) < 1e-6

    shifted = [120.0, 100.0, 40.0, 40.0]
    assert abs(compute_iou(box, shifted) - (1.0 / 3.0)) < 1e-6
    assert abs(compute_cle(box, shifted) - 20.0) < 1e-6

    disjoint = [300.0, 300.0, 20.0, 20.0]
    assert compute_iou(box, disjoint) == 0.0


def test_dataset_split_no_leakage():
    dummy_seqs = [{"name": f"Seq_{i}"} for i in range(50)]
    splits = create_sequence_splits(dummy_seqs, seed=42)
    train_set = set(splits["train"])
    val_set = set(splits["val"])
    test_set = set(splits["test"])

    assert len(train_set) + len(val_set) + len(test_set) == 50
    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)


def test_tracker_initialization_and_dynamic_selection():
    frame = np.zeros((160, 160, 3), dtype=np.uint8)
    frame[50:90, 60:100] = (200, 120, 60)
    init_box = [80.0, 70.0, 40.0, 40.0]

    for name in ["CSRT", "TLD", "MIL", "KCF"]:
        state = create_tracker_state(name, frame, init_box)
        res = update_tracker_state(state, frame)
        assert len(res["box_cwh"]) == 4
        assert 0.0 <= res["confidence"] <= 1.0
        assert res["latency_sec"] > 0.0

    dyn_mgr = create_dynamic_tracker_pool(frame, init_box)
    step = step_dynamic_trackers(dyn_mgr, frame, init_box, use_dynamic_selection=True)
    assert "KCF" in step["active_trackers"]
    assert step["availability"]["KCF"] == 1.0


def test_improvements_smoke():
    frame = np.full((160, 160, 3), 40, dtype=np.uint8)
    frame[50:90, 60:100] = (210, 130, 70)
    box = [80.0, 70.0, 40.0, 40.0]

    kf = create_kalman_filter(box)
    pred_box, vel = predict_kalman_box(kf)
    assert len(pred_box) == 4 and len(vel) == 2
    corr_box, updated = update_kalman_filter(kf, box, confidence=0.8)
    assert updated and len(corr_box) == 4

    proc, ops, qual = adaptive_preprocess_frame(frame)
    assert proc.shape == frame.shape
    assert "clahe" in ops

    app = extract_target_appearance(frame, box)
    rec_box, score = redetect_target(frame, app, box)
    assert rec_box is not None and score > 0.5


def test_model_outputs_if_installed():
    from models.decision_tree import predict_decision_tree, train_decision_tree
    from models.lightgbm_model import predict_lightgbm, train_lightgbm
    from models.xgboost_model import predict_xgboost, train_xgboost

    rng = np.random.default_rng(42)
    X = rng.normal(size=(40, 19)).astype(np.float32)
    y = rng.normal(size=(40, 4)).astype(np.float32)

    dt, _ = train_decision_tree(X, y)
    assert predict_decision_tree(dt, X[:5]).shape == (5, 4)

    xgb, _ = train_xgboost(X, y, n_estimators=5)
    assert predict_xgboost(xgb, X[:5]).shape == (5, 4)

    lgb, _ = train_lightgbm(X, y, n_estimators=5)
    assert predict_lightgbm(lgb, X[:5]).shape == (5, 4)

    try:
        from models.gru_model import predict_gru, train_gru
        X_seq = rng.normal(size=(24, 10, 19)).astype(np.float32)
        y_seq = rng.normal(size=(24, 4)).astype(np.float32)
        gru, _, _ = train_gru(X_seq, y_seq, X_seq[:8], y_seq[:8], epochs=2, batch_size=8)
        assert predict_gru(gru, X_seq[:4]).shape == (4, 4)
    except ImportError:
        print("[SKIP] PyTorch not installed yet for GRU test.")


def run_all_basic_tests():
    test_bbox_conversions()
    test_iou_and_cle()
    test_dataset_split_no_leakage()
    test_tracker_initialization_and_dynamic_selection()
    test_improvements_smoke()
    test_model_outputs_if_installed()
    print("[PASS] All basic tests passed successfully.")


if __name__ == "__main__":
    run_all_basic_tests()
