"""
Model 2: XGBoost Regressor meta-learner (lowest reported OTE on OTB-50 in MMLT 2025).

Uses MultiOutputRegressor so each bounding box coordinate [x_c, y_c, w, h]
is predicted cleanly with an XGBRegressor estimator.
"""

import time

import joblib
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor

import config


def train_xgboost(
    X_train,
    y_train,
    X_val=None,
    y_val=None,
    n_estimators=150,
    max_depth=4,
    learning_rate=0.05,
    random_state=config.RANDOM_SEED,
):
    """
    Train a MultiOutputRegressor(XGBRegressor) to predict [x_c, y_c, w, h].
    Returns (model, training_time_sec).
    """
    base_xgb = XGBRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=0.80,
        colsample_bytree=0.80,
        reg_lambda=10.0,
        objective="reg:absoluteerror",
        n_jobs=-1,
        random_state=random_state,
        verbosity=0,
    )
    model = MultiOutputRegressor(base_xgb)

    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0
    return model, train_time


def predict_xgboost(model, X):
    """Predict bounding boxes [x_c, y_c, w, h] using a trained XGBoost model."""
    return model.predict(X)


def save_xgboost(model, path):
    """Save the trained XGBoost model with joblib."""
    joblib.dump(model, path)


def load_xgboost(path):
    """Load a saved XGBoost model with joblib."""
    return joblib.load(path)
