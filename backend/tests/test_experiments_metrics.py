"""Unit tests verifying experiments/metrics.py against hand-computed examples."""

import math
import pytest

from experiments.metrics import (
    aggregate_fold_metrics,
    average_precision,
    compute_classification_metrics,
    compute_ranking_metrics,
    ndcg_at_k,
    precision_at_k,
    tune_threshold_on_train,
)


def test_hand_computed_average_precision_and_precision_at_k():
    # Sorted list of binary/graded relevances at ranks 1..5: [2, 0, 1, 0, 0]
    # Hits (rel >= 1) occur at rank 1 (P=1/1=1.0) and rank 3 (P=2/3).
    # Hand-computed AP = (1.0 + 2/3) / 2 = 5/6 = 0.8333333333
    rels = [2, 0, 1, 0, 0]
    ap = average_precision(rels)
    assert ap == pytest.approx(5.0 / 6.0, abs=1e-6)

    assert precision_at_k(rels, 1) == pytest.approx(1.0, abs=1e-6)
    assert precision_at_k(rels, 3) == pytest.approx(2.0 / 3.0, abs=1e-6)
    assert precision_at_k(rels, 5) == pytest.approx(2.0 / 5.0, abs=1e-6)
    assert average_precision([0, 0, 0]) == 0.0


def test_hand_computed_ndcg_at_k():
    # Rel list sorted by model: [1, 2, 0]
    # Gains = (2^rel - 1): [1, 3, 0]
    # DCG@3 = 1/log2(2) + 3/log2(3) + 0 = 1.0 + 3/1.5849625007 = 2.8927892607
    # Ideal sorted rels: [2, 1, 0] -> IDCG@3 = 3/log2(2) + 1/log2(3) = 3.0 + 0.6309297536 = 3.6309297536
    # Hand-computed nDCG@3 = DCG / IDCG
    rels = [1, 2, 0]
    dcg = 1.0 / math.log2(2) + 3.0 / math.log2(3)
    idcg = 3.0 / math.log2(2) + 1.0 / math.log2(3)
    expected = dcg / idcg
    assert ndcg_at_k(rels, k=3) == pytest.approx(expected, abs=1e-6)
    assert ndcg_at_k([2, 1, 0], k=3) == pytest.approx(1.0, abs=1e-6)
    assert ndcg_at_k([0, 0, 0], k=3) == 0.0


def test_compute_ranking_metrics_grouped_by_jd():
    jd_ids = ["j1", "j1", "j1", "j2", "j2", "j2"]
    scores = [0.9, 0.4, 0.7, 0.8, 0.6, 0.2]
    rels = [2, 0, 1, 0, 2, 1]
    # For j1 sorted by score: [0.9(2), 0.7(1), 0.4(0)] -> rels [2, 1, 0] -> AP=1.0, nDCG=1.0, P@1=1, P@3=2/3
    # For j2 sorted by score: [0.8(0), 0.6(2), 0.2(1)] -> rels [0, 2, 1] -> hits at r2(1/2), r3(2/3) -> AP=7/12
    expected_map = (1.0 + ((0.5 + 2.0 / 3.0) / 2.0)) / 2.0
    m = compute_ranking_metrics(jd_ids, scores, rels)
    assert m["map"] == pytest.approx(expected_map, abs=1e-6)
    assert m["p_at_1"] == pytest.approx(0.5, abs=1e-6)


def test_classification_metrics_and_train_threshold_tuning():
    train_scores = [0.1, 0.2, 0.8, 0.9]
    train_rels = [0, 0, 1, 2]
    thr = tune_threshold_on_train(train_scores, train_rels)
    assert 0.2 < thr <= 0.8
    clf = compute_classification_metrics(train_scores, train_rels, thr)
    assert clf["precision"] == 1.0
    assert clf["recall"] == 1.0
    assert clf["f1"] == 1.0
    assert clf["accuracy"] == 1.0

    agg = aggregate_fold_metrics([{"map": 0.8}, {"map": 1.0}])
    assert agg["map"]["mean"] == pytest.approx(0.9, abs=1e-4)
    assert agg["map"]["std"] == pytest.approx(0.1, abs=1e-4)
