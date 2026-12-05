"""
Model 3: LightGBM Regressor meta-learner (new proposed tree-based alternative).

Investigated for faster training/inference and improved bounding box accuracy
compared to Decision Tree and XGBoost.
"""

import time

import joblib
from lightgbm import LGBMRegressor
from sklearn.multioutput import MultiOutputRegressor

import config


def train_lightgbm(
    X_train,
    y_train,
    n_estimators=150,
    max_depth=4,
    learning_rate=0.05,
    num_leaves=15,
    random_state=config.RANDOM_SEED,
):
    """
    Train a MultiOutputRegressor(LGBMRegressor) to predict [x_c, y_c, w, h].
    Returns (model, training_time_sec).
    """
    base_lgb = LGBMRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        min_child_samples=50,
        reg_lambda=10.0,
        objective="regression_l1",
        subsample=0.80,
        colsample_bytree=0.80,
        n_jobs=-1,
        random_state=random_state,
        verbose=-1,
    )
    model = MultiOutputRegressor(base_lgb)

    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0
    return model, train_time


def predict_lightgbm(model, X):
    """Predict bounding boxes [x_c, y_c, w, h] using a trained LightGBM model."""
    return model.predict(X)


def save_lightgbm(model, path):
    """Save the trained LightGBM model with joblib."""
    joblib.dump(model, path)


def load_lightgbm(path):
    """Load a saved LightGBM model with joblib."""
    return joblib.load(path)
