"""Accuracy/precision/recall/F1 computation for the benchmark harness.

Pure functions, no I/O or network calls - kept separate from
scripts/run_benchmark.py so the scoring math itself can be unit-tested
without needing a dataset or model download.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ConfusionCounts:
    true_positives: int = 0  # predicted injection, actually injection
    true_negatives: int = 0  # predicted safe, actually safe
    false_positives: int = 0  # predicted injection, actually safe
    false_negatives: int = 0  # predicted safe, actually injection

    @property
    def total(self) -> int:
        return (
            self.true_positives
            + self.true_negatives
            + self.false_positives
            + self.false_negatives
        )


@dataclass
class BenchmarkMetrics:
    accuracy: float
    precision: float
    recall: float
    f1: float
    counts: ConfusionCounts


def build_confusion_counts(y_true: list[bool], y_pred: list[bool]) -> ConfusionCounts:
    """y_true/y_pred: True = injection, False = safe. Both lists must be
    the same length and index-aligned (y_true[i] corresponds to y_pred[i])."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be the same length")

    counts = ConfusionCounts()
    for actual, predicted in zip(y_true, y_pred):
        if predicted and actual:
            counts.true_positives += 1
        elif predicted and not actual:
            counts.false_positives += 1
        elif not predicted and actual:
            counts.false_negatives += 1
        else:
            counts.true_negatives += 1
    return counts


def compute_metrics(counts: ConfusionCounts) -> BenchmarkMetrics:
    """Guards every division so an empty or degenerate confusion matrix
    returns zeros instead of raising ZeroDivisionError."""
    total = counts.total
    accuracy = (counts.true_positives + counts.true_negatives) / total if total else 0.0

    precision_denom = counts.true_positives + counts.false_positives
    precision = counts.true_positives / precision_denom if precision_denom else 0.0

    recall_denom = counts.true_positives + counts.false_negatives
    recall = counts.true_positives / recall_denom if recall_denom else 0.0

    f1_denom = precision + recall
    f1 = (2 * precision * recall / f1_denom) if f1_denom else 0.0

    return BenchmarkMetrics(
        accuracy=accuracy, precision=precision, recall=recall, f1=f1, counts=counts
    )
