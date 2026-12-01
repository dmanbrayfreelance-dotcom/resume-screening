"""Evaluation metrics for ranking (MAP, nDCG@k, P@k) and screening classification."""

import math
from typing import Dict, Iterable, List, Sequence, Tuple
import numpy as np


def average_precision(relevances_sorted: Sequence[int]) -> float:
    """
    Binary-relevance Average Precision where relevance >= 1 is treated as relevant.
    Returns 0.0 if there are no relevant items.
    """
    hits = 0
    precisions: List[float] = []
    for idx, rel in enumerate(relevances_sorted, start=1):
        if rel >= 1:
            hits += 1
            precisions.append(hits / idx)
    if hits == 0:
        return 0.0
    return float(sum(precisions) / hits)


def ndcg_at_k(relevances_sorted: Sequence[int], k: int = 10) -> float:
    """
    Graded Normalized Discounted Cumulative Gain at cutoff k using gain (2^rel - 1).
    """
    if not relevances_sorted or k <= 0:
        return 0.0

    def _dcg(rels: Sequence[int]) -> float:
        total = 0.0
        for idx, rel in enumerate(rels[:k], start=1):
            gain = (2 ** int(rel)) - 1
            total += gain / math.log2(idx + 1)
        return total

    actual_dcg = _dcg(relevances_sorted)
    ideal_dcg = _dcg(sorted(relevances_sorted, reverse=True))
    if ideal_dcg <= 0.0:
        return 0.0
    return float(actual_dcg / ideal_dcg)


def precision_at_k(relevances_sorted: Sequence[int], k: int) -> float:
    """Fraction of top-k ranked items with relevance >= 1."""
    if k <= 0 or not relevances_sorted:
        return 0.0
    top_k = list(relevances_sorted[:k])
    denom = min(k, len(top_k))
    hits = sum(1 for r in top_k if r >= 1)
    return float(hits / denom)


def compute_ranking_metrics(
    jd_ids: Sequence[str],
    scores: Sequence[float],
    relevances: Sequence[int],
) -> Dict[str, float]:
    """Computes MAP, nDCG@10, P@1, P@3, P@5 averaged across unique JD groups."""
    grouped: Dict[str, List[Tuple[float, int]]] = {}
    for jd_id, sc, rel in zip(jd_ids, scores, relevances):
        grouped.setdefault(jd_id, []).append((float(sc), int(rel)))

    aps, ndcgs, p1s, p3s, p5s = [], [], [], [], []
    for pairs in grouped.values():
        # Deterministic sort by score descending (tie-break by order)
        ordered = sorted(pairs, key=lambda x: x[0], reverse=True)
        rels_sorted = [r for _, r in ordered]
        aps.append(average_precision(rels_sorted))
        ndcgs.append(ndcg_at_k(rels_sorted, k=10))
        p1s.append(precision_at_k(rels_sorted, k=1))
        p3s.append(precision_at_k(rels_sorted, k=3))
        p5s.append(precision_at_k(rels_sorted, k=5))

    return {
        "map": float(np.mean(aps)) if aps else 0.0,
        "ndcg_10": float(np.mean(ndcgs)) if ndcgs else 0.0,
        "p_at_1": float(np.mean(p1s)) if p1s else 0.0,
        "p_at_3": float(np.mean(p3s)) if p3s else 0.0,
        "p_at_5": float(np.mean(p5s)) if p5s else 0.0,
    }


def compute_classification_metrics(
    scores: Sequence[float],
    relevances: Sequence[int],
    threshold: float,
) -> Dict[str, float]:
    """Computes binary screening Precision, Recall, F1, Accuracy where relevance >= 1 is positive."""
    y_true = np.array([1 if int(r) >= 1 else 0 for r in relevances], dtype=np.int32)
    y_pred = np.array([1 if float(s) >= threshold else 0 for s in scores], dtype=np.int32)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / len(y_true) if len(y_true) > 0 else 0.0

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float(accuracy),
        "threshold": float(threshold),
    }


def tune_threshold_on_train(
    train_scores: Sequence[float],
    train_relevances: Sequence[int],
) -> float:
    """
    Finds the score threshold maximizing F1 strictly on training-fold observations.
    Never inspects test-fold labels.
    """
    arr = np.asarray(train_scores, dtype=np.float64)
    if arr.size == 0:
        return 0.5
    lo, hi = float(np.min(arr)), float(np.max(arr))
    if math.isclose(lo, hi):
        return lo

    candidates = np.unique(np.concatenate([np.linspace(lo, hi, 150), np.percentile(arr, np.linspace(5, 95, 37))]))
    best_thresh = float(candidates[0])
    best_f1 = -1.0
    for thr in candidates:
        metrics = compute_classification_metrics(train_scores, train_relevances, float(thr))
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_thresh = float(thr)
    return best_thresh


def aggregate_fold_metrics(fold_results: Iterable[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Aggregates per-fold dicts into {metric: {'mean': ..., 'std': ...}}."""
    rows = list(fold_results)
    if not rows:
        return {}
    keys = [k for k in rows[0].keys() if isinstance(rows[0][k], (int, float))]
    summary: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = np.array([float(r[k]) for r in rows], dtype=np.float64)
        summary[k] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals)), 4),
        }
    return summary
