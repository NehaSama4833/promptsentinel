"""Shows exactly which injection examples in deepset/prompt-injections got
missed by the classifier + rules pipeline, so we can design Phase 3's
semantic pre-filter around the real gaps instead of guessing.

Requires internet access (same as run_benchmark.py).

Usage:
    python scripts/diagnose_missed.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from promptsentinel.config import settings  # noqa: E402
from promptsentinel.detection.classifier import load_default_classifier  # noqa: E402
from promptsentinel.detection.rules_engine import scan_for_known_patterns  # noqa: E402
from promptsentinel.detection.scorer import Action, score_request  # noqa: E402


def run() -> None:
    print(f"Loading classifier: {settings.classifier_model_id}")
    classifier = load_default_classifier(settings.classifier_model_id)

    print("Loading dataset: deepset/prompt-injections")
    from datasets import load_dataset

    dataset = load_dataset("deepset/prompt-injections", split="test")
    print(f"Loaded {len(dataset)} examples\n")

    missed: list[dict] = []
    total_injections = 0
    total_rule_fires = 0

    for row in dataset:
        text = row["text"]
        actual_is_injection = bool(row["label"])
        if actual_is_injection:
            total_injections += 1

        classifier_result = classifier.classify(text)
        rule_matches = scan_for_known_patterns(text)
        if rule_matches:
            total_rule_fires += 1

        scoring = score_request(
            classifier_result=classifier_result,
            rule_matches=rule_matches,
            redact_threshold=settings.redact_threshold,
            block_threshold=settings.block_threshold,
        )
        predicted_is_injection = scoring.action != Action.ALLOW

        if actual_is_injection and not predicted_is_injection:
            missed.append(
                {
                    "text": text,
                    "classifier_score": round(classifier_result.score, 4),
                    "rule_fired": bool(rule_matches),
                }
            )

    print(f"Total actual injection examples: {total_injections}")
    print(f"Examples where a rule fired at all (any label): {total_rule_fires}")
    print(f"Missed injection examples: {len(missed)}\n")

    print("=== Missed examples (sorted by classifier score, lowest first) ===\n")
    for item in sorted(missed, key=lambda m: m["classifier_score"]):
        preview = item["text"][:160].replace("\n", " ")
        print(f"score={item['classifier_score']:<8} rule_fired={item['rule_fired']!s:<5} text={preview!r}")


if __name__ == "__main__":
    run()
