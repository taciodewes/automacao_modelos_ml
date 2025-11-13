import logging

import numpy as np
import pandas as pd
import pytest

from automl.model_trainer import ModelTrainer
from pylogcfg.pylogcfg import get_logger


class BadModel:
    """Model whose fit raises an error."""

    def fit(self, X, y):
        raise RuntimeError("fit failed intentionally")

    def predict(self, X):
        return [0] * len(X)


class SimpleModelNoProba:
    """Model with fit/predict but without predict_proba / decision_function."""

    def fit(self, X, y):
        # pretend to "learn"
        self.classes_ = sorted(set(y))

    def predict(self, X):
        # Always predict the first class
        return [self.classes_[0]] * len(X)


def make_binary_df(n=10):
    return pd.DataFrame(
        {
            "f1": np.linspace(0.1, 1.0, n),
            "target": [0, 1] * (n // 2),
        }
    )


def test_train_handles_model_fit_exception():
    logger = get_logger("test_trainer")
    trainer = ModelTrainer(logger)
    df = make_binary_df()
    with pytest.raises(RuntimeError):
        trainer.train(df, target_col="target", model=BadModel())


def test_train_all_ignores_non_callable_model(tmp_path):
    # ModelTrainer.train_all should skip non-callable entries and continue.
    logger = get_logger("test_trainer")
    trainer = ModelTrainer(logger)
    df = make_binary_df()

    models = {
        "good": lambda: SimpleModelNoProba(),
        "bad_entry": 123,  # not callable nor BaseEstimator
    }

    results = trainer.train_all(df, target_col="target", models=models)
    assert "good" in results
    assert "bad_entry" not in results  # must be skipped, not raise


def test_train_all_model_without_predict_proba_sets_roc_none():
    logger = get_logger("test_trainer")
    trainer = ModelTrainer(logger)
    df = make_binary_df()
    models = {"simple": lambda: SimpleModelNoProba()}
    results = trainer.train_all(df, target_col="target", models=models)
    assert "simple" in results
    assert results["simple"]["roc_auc"] is None
    assert "accuracy" in results["simple"]
