"""Metrics calculated only from evidence actually persisted in SQLite."""

from __future__ import annotations

import numpy as np

from aura.storage import (
    list_decisions,
    list_replay_attempts,
    list_safety_test_results,
)


EVIDENCE_FIELDS = (
    "id",
    "created_at",
    "inputs_json",
    "strategy_version",
    "explanation",
    "calculations_json",
    "safety_json",
    "order_status",
)


def calculate_metrics(db_path: str) -> dict[str, object]:
    decisions = list_decisions(db_path, limit=10000)
    replays = list_replay_attempts(db_path, limit=10000)
    safety_tests = list_safety_test_results(db_path, limit=10000)

    possible_evidence = len(decisions) * len(EVIDENCE_FIELDS)
    present_evidence = sum(
        bool(decision.get(field))
        for decision in decisions
        for field in EVIDENCE_FIELDS
    )
    evidence_completeness = (
        present_evidence / possible_evidence if possible_evidence else None
    )
    replay_accuracy = (
        sum(bool(attempt["exact_match"]) for attempt in replays) / len(replays)
        if replays
        else None
    )
    safety_test_accuracy = (
        sum(bool(result["passed"]) for result in safety_tests) / len(safety_tests)
        if safety_tests
        else None
    )
    overhead = np.asarray(
        [float(decision["save_duration_ms"]) for decision in decisions], dtype=float
    )
    return {
        "decision_count": len(decisions),
        "replay_count": len(replays),
        "safety_test_count": len(safety_tests),
        "evidence_completeness": evidence_completeness,
        "evidence_present_fields": present_evidence,
        "evidence_possible_fields": possible_evidence,
        "replay_accuracy": replay_accuracy,
        "safety_test_accuracy": safety_test_accuracy,
        "overhead_mean_ms": float(np.mean(overhead)) if overhead.size else None,
        "overhead_median_ms": float(np.median(overhead)) if overhead.size else None,
        "overhead_p95_ms": float(np.percentile(overhead, 95)) if overhead.size else None,
    }
