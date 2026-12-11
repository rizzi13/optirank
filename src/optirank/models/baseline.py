from __future__ import annotations

from typing import Any
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score


class LGBMPreRanker:
    def __init__(
        self,
        num_leaves: int = 31,
        max_depth: int = -1,
        learning_rate: float = 0.05,
        n_estimators: int = 300,
        min_child_samples: int = 50,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        random_state: int = 42,
    ) -> None:
        self.params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "boosting_type": "gbdt",
            "num_leaves": num_leaves,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "n_estimators": n_estimators,
            "min_child_samples": min_child_samples,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "random_state": random_state,
            "verbose": -1,
            "n_jobs": -1,
        }
        self.model = lgb.LGBMClassifier(**self.params)
        self.feature_names_: list[str] = []
        self.best_iteration_: int = 0

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series | np.ndarray,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | np.ndarray | None = None,
        early_stopping_rounds: int = 20,
    ) -> LGBMPreRanker:
        self.feature_names_ = list(X_train.columns)

        callbacks = []
        eval_set = None
        if X_val is not None and y_val is not None:
            eval_set = [(X_val, y_val)]
            callbacks.append(lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False))
            callbacks.append(lgb.log_evaluation(period=0))

        self.model.fit(
            X_train,
            y_train,
            eval_set=eval_set,
            callbacks=callbacks,
        )

        self.best_iteration_ = getattr(self.model, "best_iteration_", self.params["n_estimators"])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1].astype(np.float32)

    def evaluate(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> dict[str, float]:
        probs = self.predict_proba(X)
        y_true = np.asarray(y)

        eps = 1e-15
        p_clipped = np.clip(probs, eps, 1 - eps)
        loss = float(log_loss(y_true, p_clipped))
        auc = float(roc_auc_score(y_true, probs))

        p_mean = float(np.mean(y_true))
        background_entropy = -(p_mean * np.log(p_mean + eps) + (1 - p_mean) * np.log(1 - p_mean + eps))
        ne = loss / background_entropy if background_entropy > 0 else 1.0

        return {
            "log_loss": loss,
            "roc_auc": auc,
            "normalized_entropy": float(ne),
        }

    def get_feature_importances(self) -> pd.DataFrame:
        df = pd.DataFrame({
            "feature": self.feature_names_,
            "importance_split": self.model.booster_.feature_importance(importance_type="split"),
            "importance_gain": self.model.booster_.feature_importance(importance_type="gain"),
        })
        return df.sort_values(by="importance_gain", ascending=False).reset_index(drop=True)
