"""
Tests for src.models.utils.metrics — known ground truth and expected outputs.
"""

from __future__ import annotations

import math

import pytest

from src.models.utils.metrics import (
    map_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


class TestNdcgAtK:
    def test_perfect_ranking_ndcg_is_one(self) -> None:
        predicted = ["a", "b", "c"]
        ground_truth = ["a", "b"]
        assert ndcg_at_k(predicted, ground_truth, k=3) == pytest.approx(1.0)

    def test_no_relevant_items_returns_zero(self) -> None:
        assert ndcg_at_k(["x", "y"], ["a"], k=2) == pytest.approx(0.0)

    def test_relevant_at_rank_three(self) -> None:
        predicted = ["x", "y", "a"]
        ground_truth = ["a"]
        dcg = 1.0 / math.log2(4)
        idcg = 1.0 / math.log2(2)
        expected = dcg / idcg
        assert ndcg_at_k(predicted, ground_truth, k=3) == pytest.approx(expected)


class TestPrecisionAtK:
    def test_two_hits_in_top_three(self) -> None:
        predicted = ["a", "b", "x"]
        ground_truth = ["a", "b", "z"]
        assert precision_at_k(predicted, ground_truth, k=3) == pytest.approx(2 / 3)

    def test_no_hits_returns_zero(self) -> None:
        assert precision_at_k(["x", "y"], ["a"], k=2) == pytest.approx(0.0)

    def test_all_hits_returns_one(self) -> None:
        assert precision_at_k(["a", "b"], ["a", "b"], k=2) == pytest.approx(1.0)


class TestRecallAtK:
    def test_finds_all_relevant_in_top_k(self) -> None:
        predicted = ["a", "b", "x"]
        ground_truth = ["a", "b"]
        assert recall_at_k(predicted, ground_truth, k=3) == pytest.approx(1.0)

    def test_partial_recall(self) -> None:
        predicted = ["a", "x", "y"]
        ground_truth = ["a", "b", "c"]
        assert recall_at_k(predicted, ground_truth, k=3) == pytest.approx(1 / 3)

    def test_empty_ground_truth_returns_zero(self) -> None:
        assert recall_at_k(["a"], [], k=1) == pytest.approx(0.0)


class TestMapAtK:
    def test_perfect_map(self) -> None:
        predicted = ["a", "b", "c"]
        ground_truth = ["a", "b"]
        assert map_at_k(predicted, ground_truth, k=3) == pytest.approx(1.0)

    def test_single_relevant_at_rank_three(self) -> None:
        predicted = ["x", "y", "a"]
        ground_truth = ["a"]
        assert map_at_k(predicted, ground_truth, k=3) == pytest.approx(1 / 3)

    def test_no_relevant_returns_zero(self) -> None:
        assert map_at_k(["x", "y"], ["a"], k=2) == pytest.approx(0.0)
