from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from optirank.data.load import make_synthetic_avazu_df
from optirank.features.pipeline import (
    FeaturePipeline,
    prepare_train_val_features,
    MODEL_FEATURE_COLS,
)


@pytest.fixture
def synthetic_train_val_dfs() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = make_synthetic_avazu_df(n_rows=200, seed=42)
    train_df = df.iloc[:150].copy().reset_index(drop=True)
    val_df = df.iloc[150:].copy().reset_index(drop=True)
    return train_df, val_df


def test_feature_pipeline_train_val_schema(
    synthetic_train_val_dfs: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    train_df, val_df = synthetic_train_val_dfs
    train_enriched, val_enriched, pipeline = prepare_train_val_features(
        train_df, val_df, target_col="click"
    )

    for col in MODEL_FEATURE_COLS:
        assert col in train_enriched.columns, f"Missing {col} in train_enriched"
        assert col in val_enriched.columns, f"Missing {col} in val_enriched"

    assert len(train_enriched) == len(train_df)
    assert len(val_enriched) == len(val_df)

    assert not train_enriched[MODEL_FEATURE_COLS].isna().any().any()
    assert not val_enriched[MODEL_FEATURE_COLS].isna().any().any()


def test_feature_pipeline_transform_unseen_data(
    synthetic_train_val_dfs: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    train_df, _ = synthetic_train_val_dfs
    pipeline = FeaturePipeline()
    pipeline.fit_transform(train_df, target_col="click")

    novel_df = make_synthetic_avazu_df(n_rows=10, seed=999)
    novel_df["app_id"] = "completely_brand_new_app_999"
    novel_df["site_id"] = "completely_brand_new_site_999"

    transformed = pipeline.transform(novel_df)
    for col in MODEL_FEATURE_COLS:
        assert col in transformed.columns
    assert not transformed[MODEL_FEATURE_COLS].isna().any().any()
    assert transformed["app_id_te"].iloc[0] == pytest.approx(pipeline.encoder.global_prior, abs=1e-5)


def test_feature_pipeline_immutability(
    synthetic_train_val_dfs: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    train_df, val_df = synthetic_train_val_dfs
    train_copy = train_df.copy()
    val_copy = val_df.copy()

    prepare_train_val_features(train_df, val_df, target_col="click")

    pd.testing.assert_frame_equal(train_df, train_copy)
    pd.testing.assert_frame_equal(val_df, val_copy)
