"""
Model 4: CatBoost Regressor meta-learner (new proposed tree-based alternative).

Investigated for strong generalization on tabular tracker features
and reduced bounding box tracking errors.
"""

import time

import joblib
from catboost import CatBoostRegressor
from sklearn.multioutput import MultiOutputRegressor

import config


def train_catboost(
    X_train,
    y_train,
    iterations=300,
    depth=6,
    learning_rate=0.05,
    random_state=config.RANDOM_SEED,
):
    """
    Train a MultiOutputRegressor(CatBoostRegressor) to predict [x_c, y_c, w, h].
    Returns (model, training_time_sec).
    """
    base_cat = CatBoostRegressor(
        iterations=iterations,
        depth=depth,
        learning_rate=learning_rate,
        loss_function="RMSE",
        random_seed=random_state,
        verbose=0,
        thread_count=-1,
    )
    model = MultiOutputRegressor(base_cat)

    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0
    return model, train_time


def predict_catboost(model, X):
    """Predict bounding boxes [x_c, y_c, w, h] using a trained CatBoost model."""
    return model.predict(X)


def save_catboost(model, path):
    """Save the trained CatBoost model with joblib."""
    joblib.dump(model, path)


def load_catboost(path):
    """Load a saved CatBoost model with joblib."""
    return joblib.load(path)
