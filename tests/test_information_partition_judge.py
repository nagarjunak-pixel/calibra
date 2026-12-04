"""Tests for information-partitioned financial judge contamination & AUROC auditing."""

from __future__ import annotations

import math

import pytest
from fastapi.testclient import TestClient

from calibra import audit_information_partition_contamination, exact_tie_aware_auroc
from calibra.api import create_app


def test_exact_tie_aware_auroc_and_partition_contamination() -> None:
    assert exact_tie_aware_auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == pytest.approx(1.0)
    assert exact_tie_aware_auroc([0.5, 0.5, 0.5, 0.5], [1, 0, 1, 0]) == pytest.approx(0.5)

    rep = audit_information_partition_contamination(
        ground_truth_determinate=[1, 1, 0, 0, 0, 1],
        answer_exposed_verdicts=[1, 1, 1, 1, 0, 1],
        answer_masked_verdicts=[1, 1, 0, 0, 0, 1],
        calculation_correct=[1, 0, 1, 0, 1, 0],
        prose_judge_scores=[0.8, 0.75, 0.6, 0.65, 0.5, 0.55],
        executable_math_scores=[0.99, 0.05, 0.96, 0.02, 0.94, 0.08],
        max_safe_inflation=0.08,
    )
    assert rep.n_items == 6
    assert rep.exposed_false_determinacy_rate == pytest.approx(2.0 / 3.0)
    assert rep.masked_false_determinacy_rate == pytest.approx(0.0)
    assert rep.false_determinacy_inflation == pytest.approx(2.0 / 3.0)
    assert rep.executable_math_auroc == pytest.approx(1.0)
    assert rep.auroc_lift > 0.3
    assert rep.construct_contamination_hazard is True


def test_partition_validation_errors() -> None:
    with pytest.raises(ValueError):
        exact_tie_aware_auroc([0.5], [1])
    with pytest.raises(ValueError):
        exact_tie_aware_auroc([math.nan, 0.2], [1, 0])
    with pytest.raises(ValueError):
        exact_tie_aware_auroc([0.8, 0.2], [1, 2])
    with pytest.raises(ValueError):
        exact_tie_aware_auroc([0.8, 0.2], [1, 1])

    with pytest.raises(ValueError):
        audit_information_partition_contamination(
            ground_truth_determinate=[1],
            answer_exposed_verdicts=[1],
            answer_masked_verdicts=[1],
            calculation_correct=[1],
            prose_judge_scores=[0.5],
            executable_math_scores=[0.5],
        )
    with pytest.raises(ValueError):
        audit_information_partition_contamination(
            ground_truth_determinate=[1, 0],
            answer_exposed_verdicts=[1],
            answer_masked_verdicts=[1, 0],
            calculation_correct=[1, 0],
            prose_judge_scores=[0.8, 0.2],
            executable_math_scores=[0.9, 0.1],
        )
    with pytest.raises(ValueError):
        audit_information_partition_contamination(
            ground_truth_determinate=[1, 0],
            answer_exposed_verdicts=[1, 0],
            answer_masked_verdicts=[1, 0],
            calculation_correct=[1, 0],
            prose_judge_scores=[0.8, 0.2],
            executable_math_scores=[0.9, 0.1],
            max_safe_inflation=1.2,
        )
    with pytest.raises(ValueError):
        audit_information_partition_contamination(
            ground_truth_determinate=[1, 2],
            answer_exposed_verdicts=[1, 0],
            answer_masked_verdicts=[1, 0],
            calculation_correct=[1, 0],
            prose_judge_scores=[0.8, 0.2],
            executable_math_scores=[0.9, 0.1],
        )
    with pytest.raises(ValueError):
        audit_information_partition_contamination(
            ground_truth_determinate=[1, 1],
            answer_exposed_verdicts=[1, 1],
            answer_masked_verdicts=[1, 1],
            calculation_correct=[1, 0],
            prose_judge_scores=[0.8, 0.2],
            executable_math_scores=[0.9, 0.1],
        )


def test_finqa_partition_fastapi_endpoint() -> None:
    client = TestClient(create_app())
    ok = client.post(
        "/v1/finqa-partition",
        json={
            "ground_truth_determinate": [1, 0, 0, 1],
            "answer_exposed_verdicts": [1, 1, 0, 1],
            "answer_masked_verdicts": [1, 0, 0, 1],
            "calculation_correct": [1, 0, 1, 0],
            "prose_judge_scores": [0.7, 0.6, 0.65, 0.55],
            "executable_math_scores": [0.98, 0.04, 0.95, 0.05],
        },
    )
    assert ok.status_code == 200
    data = ok.json()
    assert data["construct_contamination_hazard"] is True
    assert data["executable_math_auroc"] == pytest.approx(1.0)

    bad = client.post(
        "/v1/finqa-partition",
        json={
            "ground_truth_determinate": [1, 1],
            "answer_exposed_verdicts": [1, 1],
            "answer_masked_verdicts": [1, 1],
            "calculation_correct": [1, 0],
            "prose_judge_scores": [0.7, 0.3],
            "executable_math_scores": [0.9, 0.1],
        },
    )
    assert bad.status_code == 422
