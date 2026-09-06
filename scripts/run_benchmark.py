"""Runs the classifier + rules engine against the deepset/prompt-injections
benchmark and reports accuracy/precision/recall/F1, both for the classifier
alone and for the full detection pipeline (classifier + rules combined).

Requires internet access to huggingface.co to download the dataset (and the
classifier model, if not already cached from Phase 1) - run this on your
own machine, not inside a network-restricted sandbox.

Usage:
    python scripts/run_benchmark.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

# Allow running as `python scripts/run_benchmark.py` directly without
# installing the package - adds src/ to the import path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from promptsentinel.config import settings  # noqa: E402
from promptsentinel.detection.classifier import load_default_classifier  # noqa: E402
from promptsentinel.detection.rules_engine import scan_for_known_patterns  # noqa: E402
from promptsentinel.detection.scorer import Action, score_request  # noqa: E402
from promptsentinel.eval.metrics import build_confusion_counts, compute_metrics  # noqa: E402

CLASSIFIER_DECISION_THRESHOLD = 0.5


def load_benchmark_dataset():
    from datasets import load_dataset

    # deepset/prompt-injections columns: "text" and "label"
    # (label 1 = injection, 0 = benign). Eval against the "test" split.
    return load_dataset("deepset/prompt-injections", split="test")


def run() -> None:
    print(f"Loading classifier: {settings.classifier_model_id}")
    classifier = load_default_classifier(settings.classifier_model_id)

    print("Loading dataset: deepset/prompt-injections")
    dataset = load_benchmark_dataset()
    print(f"Loaded {len(dataset)} examples")

    y_true: list[bool] = []
    y_pred_classifier_only: list[bool] = []
    y_pred_full_pipeline: list[bool] = []

    start = time.time()
    for i, row in enumerate(dataset):
        text = row["text"]
        actual_is_injection = bool(row["label"])

        classifier_result = classifier.classify(text)
        rule_matches = scan_for_known_patterns(text)
        scoring = score_request(
            classifier_result=classifier_result,
            rule_matches=rule_matches,
            redact_threshold=settings.redact_threshold,
            block_threshold=settings.block_threshold,
        )

        y_true.append(actual_is_injection)
        y_pred_classifier_only.append(
            classifier_result.score >= CLASSIFIER_DECISION_THRESHOLD
        )
        # Anything the scorer doesn't ALLOW counts as "flagged" for accuracy
        # purposes (both redact and block are correct catches, just
        # different remediation).
        y_pred_full_pipeline.append(scoring.action != Action.ALLOW)

        if (i + 1) % 50 == 0:
            print(f"  ...{i + 1}/{len(dataset)}")

    elapsed = time.time() - start

    classifier_only_metrics = compute_metrics(
        build_confusion_counts(y_true, y_pred_classifier_only)
    )
    full_pipeline_metrics = compute_metrics(
        build_confusion_counts(y_true, y_pred_full_pipeline)
    )

    report = {
        "dataset": "deepset/prompt-injections (test split)",
        "num_examples": len(dataset),
        "elapsed_seconds": round(elapsed, 2),
        "classifier_only": {
            "accuracy": classifier_only_metrics.accuracy,
            "precision": classifier_only_metrics.precision,
            "recall": classifier_only_metrics.recall,
            "f1": classifier_only_metrics.f1,
        },
        "full_pipeline": {
            "accuracy": full_pipeline_metrics.accuracy,
            "precision": full_pipeline_metrics.precision,
            "recall": full_pipeline_metrics.recall,
            "f1": full_pipeline_metrics.f1,
        },
    }

    print("\n=== Benchmark Report ===")
    print(json.dumps(report, indent=2))

    target_met = full_pipeline_metrics.accuracy >= 0.90
    print(
        f"\n>90% accuracy target: {'MET' if target_met else 'NOT MET'} "
        f"(full pipeline accuracy = {full_pipeline_metrics.accuracy:.2%})"
    )

    out_dir = Path(__file__).resolve().parent.parent / "reports"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "benchmark_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved report to {out_path}")


if __name__ == "__main__":
    run()
