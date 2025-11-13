"""
Model training utilities.

Provides ModelTrainer which can train a single model or a dictionary
of models (factories/callables) and return a standardized result set.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Tuple, Union

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ModelFactory = Callable[[], BaseEstimator]
ModelResult = Dict[str, Any]
ModelResultsDict = Dict[str, ModelResult]


class ModelTrainer:
    """
    Trainer utility for supervised classification problems.

    Parameters
    ----------
    logger : logging.Logger
        Logger instance to record messages.
    random_state : int
        Random seed used for splits / reproducibility.
    """

    def __init__(self, logger: logging.Logger, random_state: int = 42) -> None:
        self.logger = logger
        self.random_state = random_state

    def _split_data(
        self,
        df: pd.DataFrame,
        target_col: str,
        test_size: float = 0.2,
        stratify: bool = True,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Split features/target into train/test with optional stratification."""
        X: pd.DataFrame = df.drop(columns=[target_col])
        y: pd.Series = df[target_col]
        strat = y if stratify else None

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=strat
        )
        self.logger.info("Train: %d | Test: %d", len(X_train), len(X_test))
        return X_train, X_test, y_train, y_test

    def _scale(
        self, X_train: pd.DataFrame, X_test: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Standardize numeric features and keep DataFrame shape/columns/index."""
        scaler = StandardScaler()
        scaler.fit(X_train)

        X_train_scaled = pd.DataFrame(
            scaler.transform(X_train), columns=X_train.columns, index=X_train.index
        )
        X_test_scaled = pd.DataFrame(
            scaler.transform(X_test), columns=X_test.columns, index=X_test.index
        )
        return X_train_scaled, X_test_scaled

    def train(
        self,
        df: pd.DataFrame,
        target_col: str,
        model: BaseEstimator,
        test_size: float = 0.2,
    ) -> ModelResult:
        """
        Train and evaluate a single model instance.

        Returns
        -------
        dict
            Dictionary containing model, metrics, and classification report.
        """
        X_train, X_test, y_train, y_test = self._split_data(df, target_col, test_size)
        X_train_s, X_test_s = self._scale(X_train, X_test)

        try:
            model.fit(X_train_s, y_train)
            preds = model.predict(X_test_s)

            acc: float = accuracy_score(y_test, preds) * 100.0
            f1: float = f1_score(y_test, preds, average="weighted")
            precision: float = precision_score(
                y_test, preds, average="weighted", zero_division=0
            )
            recall: float = recall_score(
                y_test, preds, average="weighted", zero_division=0
            )
            report: Dict[str, Any] = classification_report(
                y_test, preds, output_dict=True, zero_division=0
            )

            # ROC-AUC when available
            roc_auc: Union[float, None] = None
            try:
                if hasattr(model, "predict_proba"):
                    proba = model.predict_proba(X_test_s)
                    if proba.shape[1] == 2:
                        roc_auc = roc_auc_score(y_test, proba[:, 1])
                    else:
                        roc_auc = roc_auc_score(y_test, proba, multi_class="ovr")
                elif hasattr(model, "decision_function"):
                    dec = model.decision_function(X_test_s)
                    if dec.ndim == 1:
                        roc_auc = roc_auc_score(y_test, dec)
            except Exception:
                roc_auc = None

            self.logger.info(
                "Model trained: acc: %.2f%% | F1: %.3f | Prec: %.3f | Recall: %.3f | ROC-AUC: %s",
                acc,
                f1,
                precision,
                recall,
                f"{roc_auc:.6f}" if roc_auc else "N/A",
            )

            return {
                "model": model,
                "accuracy": acc,
                "f1": f1,
                "precision": precision,
                "recall": recall,
                "roc_auc": roc_auc,
                "report": report,
            }

        except Exception as exc:
            self.logger.error("Failed training model: %s", exc)
            raise

    def train_all(
        self,
        df: pd.DataFrame,
        target_col: str,
        models: Dict[str, ModelFactory],
        test_size: float = 0.2,
    ) -> ModelResultsDict:
        """
        Train and evaluate multiple models provided as factories (callables).

        Parameters
        ----------
        df : pd.DataFrame
            The dataset containing features and target.
        target_col : str
            The name of the target column.
        models : dict[str, Callable[[], BaseEstimator]]
            Mapping of model name -> model factory (callable that returns a model).
        test_size : float, optional
            Test set proportion, by default 0.2.

        Returns
        -------
        dict[str, dict[str, Any]]
            Mapping of model name -> training results.
        """
        results: ModelResultsDict = {}

        X_train, X_test, y_train, y_test = self._split_data(df, target_col, test_size)
        X_train_s, X_test_s = self._scale(X_train, X_test)

        for name, factory in models.items():
            self.logger.info("Training %s...", name)
            try:
                # Instantiate model from factory if callable, otherwise accept instance
                if callable(factory):
                    model_instance = factory()
                elif isinstance(factory, BaseEstimator):
                    model_instance = factory
                else:
                    raise TypeError(
                        "Model must be a callable (factory) or BaseEstimator instance."
                    )

                model_instance.fit(X_train_s, y_train)
                preds = model_instance.predict(X_test_s)

                acc: float = accuracy_score(y_test, preds) * 100.0
                f1: float = f1_score(y_test, preds, average="weighted")
                precision: float = precision_score(
                    y_test, preds, average="weighted", zero_division=0
                )
                recall: float = recall_score(
                    y_test, preds, average="weighted", zero_division=0
                )
                report: Dict[str, Any] = classification_report(
                    y_test, preds, output_dict=True, zero_division=0
                )

                roc_auc: Union[float, None] = None
                try:
                    if hasattr(model_instance, "predict_proba"):
                        proba = model_instance.predict_proba(X_test_s)
                        if proba.shape[1] == 2:
                            roc_auc = roc_auc_score(y_test, proba[:, 1])
                        else:
                            roc_auc = roc_auc_score(y_test, proba, multi_class="ovr")
                    elif hasattr(model_instance, "decision_function"):
                        dec = model_instance.decision_function(X_test_s)
                        if dec.ndim == 1:
                            roc_auc = roc_auc_score(y_test, dec)
                except Exception:
                    roc_auc = None

                results[name] = {
                    "model": model_instance,
                    "accuracy": acc,
                    "f1": f1,
                    "precision": precision,
                    "recall": recall,
                    "roc_auc": roc_auc,
                    "report": report,
                }

                self.logger.info("%s -> accuracy: %.2f%%", name, acc)

            except Exception as exc:
                self.logger.error("Failed to train %s: %s", name, exc)
                continue  # allow partial success

        return results
