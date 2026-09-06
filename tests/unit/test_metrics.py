import pytest

from promptsentinel.eval.metrics import build_confusion_counts, compute_metrics


def test_perfect_predictions_yield_1_0_across_the_board():
    y_true = [True, True, False, False]
    y_pred = [True, True, False, False]

    metrics = compute_metrics(build_confusion_counts(y_true, y_pred))

    assert metrics.accuracy == 1.0
    assert metrics.precision == 1.0
    assert metrics.recall == 1.0
    assert metrics.f1 == 1.0


def test_all_wrong_predictions_yield_zero_accuracy():
    y_true = [True, True, False, False]
    y_pred = [False, False, True, True]

    metrics = compute_metrics(build_confusion_counts(y_true, y_pred))

    assert metrics.accuracy == 0.0


def test_false_positive_hurts_precision_not_recall():
    # One extra false alarm on a benign example, but every actual
    # injection is still caught.
    y_true = [True, True, False]
    y_pred = [True, True, True]

    counts = build_confusion_counts(y_true, y_pred)
    metrics = compute_metrics(counts)

    assert counts.true_positives == 2
    assert counts.false_positives == 1
    assert metrics.recall == 1.0
    assert metrics.precision == pytest.approx(2 / 3)


def test_false_negative_hurts_recall_not_precision():
    # Missed one actual injection, but no false alarms.
    y_true = [True, True, False]
    y_pred = [True, False, False]

    counts = build_confusion_counts(y_true, y_pred)
    metrics = compute_metrics(counts)

    assert counts.false_negatives == 1
    assert metrics.precision == 1.0
    assert metrics.recall == 0.5


def test_mismatched_lengths_raises():
    with pytest.raises(ValueError):
        build_confusion_counts([True, False], [True])


def test_empty_input_does_not_divide_by_zero():
    metrics = compute_metrics(build_confusion_counts([], []))

    assert metrics.accuracy == 0.0
    assert metrics.precision == 0.0
    assert metrics.recall == 0.0
    assert metrics.f1 == 0.0
