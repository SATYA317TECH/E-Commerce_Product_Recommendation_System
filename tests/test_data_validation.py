"""Tests for src.data.validation — nulls, row counts, sparsity, images, prices."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.validation import (
    validate_interactions_df,
    validate_items_df,
    validate_sparsity,
)


class TestNullDetection:
    def test_interactions_null_user_id_raises(self, sample_interactions_df: pd.DataFrame) -> None:
        df = sample_interactions_df.copy()
        df.loc[0, "user_id"] = None
        with pytest.raises(ValueError, match="null values"):
            validate_interactions_df(df)

    def test_items_null_title_raises(self, sample_items_df: pd.DataFrame) -> None:
        df = sample_items_df.copy()
        df.loc[0, "title"] = None
        with pytest.raises(ValueError, match="null values"):
            validate_items_df(df)

    def test_interactions_missing_required_column_raises(self) -> None:
        df = pd.DataFrame({"user_id": ["U1"], "rating": [5.0]})
        with pytest.raises(ValueError, match="missing columns"):
            validate_interactions_df(df)


class TestRowCountChecks:
    def test_empty_interactions_raises(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            validate_interactions_df(pd.DataFrame())

    def test_empty_items_raises(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            validate_items_df(pd.DataFrame())

    def test_valid_interactions_passes(self, sample_interactions_df: pd.DataFrame) -> None:
        validate_interactions_df(sample_interactions_df)

    def test_valid_items_passes(self, sample_items_df: pd.DataFrame) -> None:
        validate_items_df(sample_items_df)


class TestSparsityCalculation:
    def test_sparsity_ratio_computed_correctly(
        self, sample_interactions_df: pd.DataFrame
    ) -> None:
        n_users = sample_interactions_df["user_id"].nunique()
        n_items = sample_interactions_df["item_id"].nunique()
        n_interactions = len(sample_interactions_df)
        expected_density = n_interactions / (n_users * n_items)
        expected_sparsity = 1.0 - expected_density

        ratio = validate_sparsity(
            sample_interactions_df,
            max_sparsity_ratio=1.0,
        )
        assert ratio == pytest.approx(expected_sparsity)

    def test_sparsity_exceeds_max_raises(self, sample_interactions_df: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="Sparsity validation failed"):
            validate_sparsity(sample_interactions_df, max_sparsity_ratio=-1.0)

    def test_sparsity_zero_users_raises(self) -> None:
        df = pd.DataFrame({"user_id": [], "item_id": [], "event_timestamp": []})
        with pytest.raises(ValueError, match="zero distinct"):
            validate_sparsity(df)


class TestImageUrlValidation:
    def test_invalid_image_url_raises(self, sample_items_df: pd.DataFrame) -> None:
        df = sample_items_df.copy()
        df.loc[0, "image_url"] = "not-a-valid-url"
        with pytest.raises(ValueError, match="image_url"):
            validate_items_df(df)

    def test_valid_http_urls_pass(self, sample_items_df: pd.DataFrame) -> None:
        validate_items_df(sample_items_df)


class TestPriceRangeValidation:
    def test_negative_price_raises(self, sample_items_df: pd.DataFrame) -> None:
        df = sample_items_df.copy()
        df.loc[0, "price"] = -1.0
        with pytest.raises(ValueError, match="negative prices"):
            validate_items_df(df)

    def test_non_numeric_price_raises(self, sample_items_df: pd.DataFrame) -> None:
        df = sample_items_df.copy()
        df["price"] = df["price"].astype(object)
        df.loc[0, "price"] = "not-a-price"
        with pytest.raises(ValueError, match="not numeric"):
            validate_items_df(df)

    def test_rating_out_of_range_raises(self, sample_interactions_df: pd.DataFrame) -> None:
        df = sample_interactions_df.copy()
        df.loc[0, "rating"] = 6.0
        with pytest.raises(ValueError, match="outside \\[1.0, 5.0\\]"):
            validate_interactions_df(df)
