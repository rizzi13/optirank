from __future__ import annotations

from typing import Tuple
import pandas as pd

from optirank.features.definitions import build_context_features
from optirank.features.history import compute_point_in_time_user_features
from optirank.features.target_encoder import OutOfFoldTargetEncoder

TARGET_ENCODE_COLS = ["app_id", "site_id", "device_model"]

MODEL_FEATURE_COLS = [
    "hour_sin",
    "hour_cos",
    "banner_area",
    "banner_aspect_ratio",
    "is_mobile_web",
    "user_historical_impressions",
    "user_campaign_historical_count",
    "is_user_ad_fatigued",
    "app_id_te",
    "site_id_te",
    "device_model_te",
]


class FeaturePipeline:
    def __init__(self, target_encode_cols: list[str] | None = None) -> None:
        self.target_encode_cols = target_encode_cols or TARGET_ENCODE_COLS
        self.encoder = OutOfFoldTargetEncoder(cols=self.target_encode_cols, n_splits=5, m=10.0)

    def fit_transform(self, train_df: pd.DataFrame, target_col: str = "click") -> pd.DataFrame:
        df = train_df.copy()
        df = build_context_features(df)
        df = compute_point_in_time_user_features(df)
        df = self.encoder.fit_transform(df, target_col=target_col)
        return df

    def transform(self, test_df: pd.DataFrame) -> pd.DataFrame:
        df = test_df.copy()
        df = build_context_features(df)
        df = compute_point_in_time_user_features(df)
        df = self.encoder.transform(df)
        return df


def prepare_train_val_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    target_col: str = "click",
) -> Tuple[pd.DataFrame, pd.DataFrame, FeaturePipeline]:
    pipeline = FeaturePipeline()
    train_enriched = pipeline.fit_transform(train_df, target_col=target_col)
    val_enriched = pipeline.transform(val_df)
    return train_enriched, val_enriched, pipeline
