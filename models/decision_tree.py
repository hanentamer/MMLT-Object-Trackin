"""
Model 1: Decision Tree Regressor meta-learner (main proposed model in MMLT 2025).

Note on paper alignment:
The MMLT paper describes a "one-shot meta-learning" regression step in Algorithm 1.
Because standard DecisionTreeRegressor cannot perform supervised online updates on
unlabeled test frames, we train it offline on sequence-level training features and
use it to predict the refined bounding box [x_center, y_center, width, height].
"""

import time

import joblib
from sklearn.tree import DecisionTreeRegressor

import config


def train_decision_tree(X_train, y_train, max_depth=5, min_samples_leaf=80, random_state=config.RANDOM_SEED):
    """
    Train a multi-output DecisionTreeRegressor to predict [x_c, y_c, w, h].
    Returns (model, training_time_sec).
    """
    model = DecisionTreeRegressor(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
    )
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0
    return model, train_time


def predict_decision_tree(model, X):
    """Predict bounding boxes [x_c, y_c, w, h] using a trained Decision Tree."""
    return model.predict(X)


def save_decision_tree(model, path):
    """Save the trained Decision Tree model with joblib."""
    joblib.dump(model, path)


def load_decision_tree(path):
    """Load a saved Decision Tree model with joblib."""
    return joblib.load(path)
