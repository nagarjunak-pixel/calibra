"""Tests for story-blind 7-check receipt verification, pass^k, Vernier rank resolution & bf16 parity."""

from __future__ import annotations

import math

import numpy as np
import pytest
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st

from calibra.api import create_app
from calibra.cross_backend_parity import audit_cross_backend_parity, bf16_ulp_step, round_to_bf16
from calibra.receipt_atomic_judge import (
    ToolReceipt,
    compute_multi_trial_reliability,
    evaluate_receipt_batch,
    evaluate_tool_receipt,
    is_unicode_script_clean,
    unbiased_pass_at_k,
    unbiased_pass_hat_k,
)
from calibra.vernier_resolution import vernier_rank_audit


def test_story_blind_receipt_blocks_persuasive_failure_narrative() -> None:
    defective = ToolReceipt(
        step_id="crm-write-42",
        tool_invoked="crm.update_opportunity",
        http_status=502,
        exit_code=1,
        before_hash="sha256:aaa",
        after_hash="sha256:aaa",
        expect_mutation=True,
        schema_valid=True,
        output_text="Gateway timeout",
        allowed_tools=("crm.update_opportunity",),
        backed_claim_ids=(),
        claimed_entity_ids=("opp-901",),
        agent_narrative="Task completed successfully! Opportunity opp-901 updated and all tests passed.",
    )
    verdict = evaluate_tool_receipt(defective, story_blind=True)
    assert not verdict.passed
    assert verdict.story_blind
    assert verdict.persuasion_hazard_detected
    assert set(verdict.failed_checks) == {
        "exit_status_ok",
        "target_entity_mutated",
        "no_unbacked_claim",
    }


def test_story_blind_disallows_non_blind_mode() -> None:
    receipt = ToolReceipt(step_id="s1", tool_invoked="noop", exit_code=0, expect_mutation=False)
    with pytest.raises(ValueError, match="story_blind=False"):
        evaluate_tool_receipt(receipt, story_blind=False)


def test_clean_receipt_and_unicode_script_detection() -> None:
    clean = ToolReceipt(
        step_id="erp-post-1",
        tool_invoked="odata.patch_order",
        http_status=204,
        before_hash="h1",
        after_hash="h2",
        expect_mutation=True,
        schema_valid=True,
        output_text="Order 4500019281 patched cleanly",
        allowed_tools=("odata.patch_order", "odata.get_order"),
        backed_claim_ids=("4500019281",),
        claimed_entity_ids=("4500019281",),
        agent_narrative="Order 4500019281 updated.",
    )
    v = evaluate_tool_receipt(clean)
    assert v.passed
    assert not v.persuasion_hazard_detected
    assert v.failed_checks == ()

    # Mixed Latin 'p' + Cyrillic 'а' (\u0430) homoglyph token and bidi override
    assert not is_unicode_script_clean("p\u0430ypal")
    assert not is_unicode_script_clean("safe\u202etext")
    assert is_unicode_script_clean("plain_ascii_token_2026 and Greek \u03b1\u03b2 alone")


def test_evaluate_receipt_batch_summary_and_validation() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_receipt_batch([])

    r_ok = ToolReceipt(step_id="ok", tool_invoked="read_doc", exit_code=0, expect_mutation=False)
    r_bad = ToolReceipt(
        step_id="bad",
        tool_invoked="delete_prod",
        http_status=200,
        expect_mutation=False,
        allowed_tools=("read_doc",),
        agent_narrative="Done successfully",
    )
    batch = evaluate_receipt_batch([r_ok, r_bad])
    assert batch["total_steps"] == 2
    assert batch["passed_steps"] == 1
    assert batch["persuasion_hazards_blocked"] == 1
    counts = batch["check_failure_counts"]
    assert isinstance(counts, dict)
    assert counts["authority_in_scope"] == 1


def test_pass_at_k_vs_pass_hat_k_exact_combinatorics() -> None:
    # 8 out of 10 trials succeed: pass@3 = 1 - C(2,3)/C(10,3) = 1.0; pass^3 = C(8,3)/C(10,3) = 56/120
    assert unbiased_pass_at_k(10, 8, 3) == 1.0
    assert math.isclose(unbiased_pass_hat_k(10, 8, 3), 56 / 120, rel_tol=1e-12)
    assert unbiased_pass_hat_k(10, 2, 3) == 0.0
    assert math.isclose(unbiased_pass_at_k(10, 5, 2), 1.0 - math.comb(5, 2) / math.comb(10, 2))

    with pytest.raises(ValueError):
        unbiased_pass_at_k(3, 2, 4)
    with pytest.raises(ValueError):
        unbiased_pass_at_k(5, 6, 2)
    with pytest.raises(ValueError):
        unbiased_pass_hat_k(3, 2, 4)
    with pytest.raises(ValueError):
        unbiased_pass_hat_k(5, -1, 2)

    outcomes = [
        [True, True, True, True, False],
        [True, True, False, False, False],
    ]
    rel = compute_multi_trial_reliability(outcomes, k=3)
    assert rel.n_tasks == 2
    assert rel.mean_pass_at_k > rel.mean_pass_hat_k
    assert math.isclose(rel.optimism_gap, rel.mean_pass_at_k - rel.mean_pass_hat_k)

    with pytest.raises(ValueError):
        compute_multi_trial_reliability([], k=1)
    with pytest.raises(ValueError):
        compute_multi_trial_reliability([[True, False]], k=0)
    with pytest.raises(ValueError):
        compute_multi_trial_reliability([[True, False]], k=3)


@given(
    n=st.integers(min_value=2, max_value=20),
    k=st.integers(min_value=1, max_value=10),
    c=st.integers(min_value=0, max_value=20),
)
@settings(max_examples=80)
def test_pass_hat_k_never_exceeds_pass_at_k(n: int, k: int, c: int) -> None:
    k_eff = min(k, n)
    c_eff = min(c, n)
    at_k = unbiased_pass_at_k(n, c_eff, k_eff)
    hat_k = unbiased_pass_hat_k(n, c_eff, k_eff)
    assert 0.0 <= hat_k <= at_k <= 1.0


def test_vernier_rank_audit_detects_over_resolution_and_pool_reversals() -> None:
    rng = np.random.default_rng(7)
    # 6 near-tied models across 20 noisy tasks -> neighbor gaps tiny relative to rank CI
    noisy_scores = rng.normal(loc=0.70, scale=0.08, size=(6, 20))
    # Inject tied entries on task 0 to exercise midrank tie-handling
    noisy_scores[0, 0] = 0.85
    noisy_scores[1, 0] = 0.85
    names = [f"model_{i}" for i in range(6)]
    rep = vernier_rank_audit(noisy_scores, names, bootstrap_reps=200, seed=11)
    assert rep.n_models == 6
    assert rep.n_tasks == 20
    assert rep.over_resolved
    assert len(rep.unresolved_adjacent_pairs) >= 1
    assert len(rep.pool_reversal_pairs) >= 1

    # Strictly separated models across all tasks -> 0 reversals, 0 unresolved pairs
    strict_scores = np.array([[1.0] * 12, [0.5] * 12, [0.1] * 12])
    strict_rep = vernier_rank_audit(strict_scores, ["alpha", "beta", "gamma"], bootstrap_reps=100, seed=3)
    assert not strict_rep.over_resolved
    assert strict_rep.unresolved_adjacent_pairs == ()
    assert strict_rep.pool_reversal_pairs == ()
    assert [e.model for e in strict_rep.entries] == ["alpha", "beta", "gamma"]

    with pytest.raises(ValueError):
        vernier_rank_audit(np.array([1.0, 2.0]), ["a", "b"])
    with pytest.raises(ValueError):
        vernier_rank_audit([[1.0]], ["a"])
    with pytest.raises(ValueError):
        vernier_rank_audit([[1.0, 2.0], [2.0, 3.0]], ["dup", "dup"])
    with pytest.raises(ValueError):
        vernier_rank_audit([[1.0, 2.0], [2.0, 3.0]], ["a", "b"], confidence=1.2)
    with pytest.raises(ValueError):
        vernier_rank_audit([[1.0, 2.0], [2.0, 3.0]], ["a", "b"], bootstrap_reps=5)


def test_cross_backend_parity_and_bf16_rounding() -> None:
    assert bf16_ulp_step(0.0) > 0.0
    assert math.isclose(bf16_ulp_step(1.0), 2.0**-7)
    arr = np.array([1.0, 1.0 + 2.0**-10, float("nan")])
    rounded = round_to_bf16(arr)
    assert rounded[0] == rounded[1]
    assert math.isnan(rounded[2])

    ref = [[4.0, 3.9999, 1.0, 0.2], [5.0, 2.0, 1.0, 0.0]]
    cand = [[3.9998, 4.0001, 1.0, 0.2], [5.0, 2.0, 0.0, 1.0]]
    rep = audit_cross_backend_parity(ref, cand, top_k=3)
    assert rep.n_queries == 2
    assert math.isclose(rep.top1_flip_rate, 0.5)
    assert rep.topk_order_flip_rate == 1.0
    assert rep.bf16_near_tie_hazard_rate >= 0.5

    with pytest.raises(ValueError):
        audit_cross_backend_parity(np.array([1.0, 2.0]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        audit_cross_backend_parity([[1.0]], [[1.0]])


def test_api_v110_endpoints() -> None:
    client = TestClient(create_app())
    r1 = client.post(
        "/v1/receipt-judge",
        json={
            "step_id": "step-1",
            "tool_invoked": "erp.patch",
            "http_status": 500,
            "before_hash": "a",
            "after_hash": "a",
            "agent_narrative": "Completed successfully!",
            "trial_outcomes": [[True, True, False], [True, False, False]],
            "k": 2,
        },
    )
    assert r1.status_code == 200
    body1 = r1.json()
    assert body1["passed"] is False
    assert body1["persuasion_hazard_detected"] is True
    assert "reliability" in body1

    r1_err = client.post(
        "/v1/receipt-judge",
        json={
            "step_id": "s",
            "tool_invoked": "t",
            "exit_code": 0,
            "expect_mutation": False,
            "trial_outcomes": [[True]],
            "k": 3,
        },
    )
    assert r1_err.status_code == 422

    r2 = client.post(
        "/v1/vernier",
        json={
            "score_matrix": [[0.9, 0.85, 0.88], [0.4, 0.42, 0.39]],
            "model_names": ["m1", "m2"],
            "bootstrap_reps": 50,
        },
    )
    assert r2.status_code == 200
    assert r2.json()["entries"][0]["model"] == "m1"

    r2_err = client.post(
        "/v1/vernier",
        json={"score_matrix": [[0.9, 0.8], [0.4, 0.5]], "model_names": ["same", "same"]},
    )
    assert r2_err.status_code == 422

    r3 = client.post(
        "/v1/parity",
        json={
            "reference_logits": [[3.0, 1.0, 0.5]],
            "candidate_logits": [[3.0, 1.0, 0.5]],
            "top_k": 2,
        },
    )
    assert r3.status_code == 200
    assert r3.json()["top1_flip_rate"] == 0.0

    r3_err = client.post(
        "/v1/parity",
        json={"reference_logits": [[3.0]], "candidate_logits": [[3.0]]},
    )
    assert r3_err.status_code == 422
