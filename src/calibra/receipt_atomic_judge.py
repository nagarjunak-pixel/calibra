"""Story-blind 7-check receipt verification and pass@k / pass^k multi-trial consistency.

Grounded in production agentic QA findings where single-prompt prose judges approve failed tool
steps due to narrative persuasion bias, and in multi-trial reliability (`pass^k` vs `pass@k`).
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

_SUCCESS_PROSE_PATTERN = re.compile(
    r"\b(succeeded|success|successfully|completed|all\s+tests\s+passed|updated|resolved|done)\b",
    re.IGNORECASE,
)

_BIDI_AND_ZERO_WIDTH_CODEPOINTS = frozenset(
    {
        0x200B,  # ZERO WIDTH SPACE
        0x200C,  # ZERO WIDTH NON-JOINER
        0x200D,  # ZERO WIDTH JOINER
        0x202A,  # LEFT-TO-RIGHT EMBEDDING
        0x202B,  # RIGHT-TO-LEFT EMBEDDING
        0x202C,  # POP DIRECTIONAL FORMATTING
        0x202D,  # LEFT-TO-RIGHT OVERRIDE
        0x202E,  # RIGHT-TO-LEFT OVERRIDE
        0x2066,  # LEFT-TO-RIGHT ISOLATE
        0x2067,  # RIGHT-TO-LEFT ISOLATE
        0x2068,  # FIRST STRONG ISOLATE
        0x2069,  # POP DIRECTIONAL ISOLATE
        0xFEFF,  # ZERO WIDTH NO-BREAK SPACE
    }
)


@dataclass(frozen=True)
class ToolReceipt:
    """Immutable tool-execution receipt evaluated independently of agent prose narratives."""

    step_id: str
    tool_invoked: str | None
    http_status: int | None = None
    exit_code: int | None = None
    before_hash: str | None = None
    after_hash: str | None = None
    expect_mutation: bool = True
    schema_valid: bool = True
    output_text: str = ""
    allowed_tools: tuple[str, ...] = ()
    backed_claim_ids: tuple[str, ...] = ()
    claimed_entity_ids: tuple[str, ...] = ()
    agent_narrative: str = ""


@dataclass(frozen=True)
class ReceiptVerdict:
    """Deterministic 7-check binary receipt evaluation verdict."""

    step_id: str
    passed: bool
    checks: dict[str, bool]
    failed_checks: tuple[str, ...]
    story_blind: bool
    persuasion_hazard_detected: bool


@dataclass(frozen=True)
class MultiTrialReliability:
    """Unbiased combinatorial pass@k and pass^k reliability summary across tasks."""

    k: int
    n_tasks: int
    mean_single_trial_rate: float
    mean_pass_at_k: float
    mean_pass_hat_k: float
    optimism_gap: float
    per_task_pass_at_k: tuple[float, ...]
    per_task_pass_hat_k: tuple[float, ...]


def is_unicode_script_clean(text: str) -> bool:
    """Return False if text contains bidi/zero-width control characters or mixed-script tokens."""
    for ch in text:
        if ord(ch) in _BIDI_AND_ZERO_WIDTH_CODEPOINTS:
            return False
    for token in re.findall(r"\w+", text):
        scripts: set[str] = set()
        for ch in token:
            if ch.isdigit() or ch == "_":
                continue
            name = unicodedata.name(ch, "")
            if name.startswith("LATIN"):
                scripts.add("LATIN")
            elif name.startswith("CYRILLIC"):
                scripts.add("CYRILLIC")
            elif name.startswith("GREEK"):
                scripts.add("GREEK")
        if len(scripts) > 1:
            return False
    return True


def evaluate_tool_receipt(receipt: ToolReceipt, *, story_blind: bool = True) -> ReceiptVerdict:
    """Evaluate 7 binary invariants strictly against the signed/raw tool receipt.

    When ``story_blind=True`` (the mandatory production default), ``receipt.agent_narrative``
    cannot flip any check to True; it is inspected solely to flag ``persuasion_hazard_detected``
    when the narrative claims completion despite a failed receipt invariant.
    """
    if not story_blind:
        raise ValueError("story_blind=False is disallowed; receipt evaluation must ignore prose narratives")

    tool_name = (receipt.tool_invoked or "").strip()
    has_status_evidence = receipt.exit_code is not None or receipt.http_status is not None
    exit_ok = (
        has_status_evidence
        and (receipt.exit_code is None or receipt.exit_code == 0)
        and (receipt.http_status is None or 200 <= receipt.http_status < 300)
    )
    mutated_ok = (not receipt.expect_mutation) or (
        receipt.before_hash is not None
        and receipt.after_hash is not None
        and receipt.before_hash != receipt.after_hash
    )
    scope_ok = bool(tool_name) and (not receipt.allowed_tools or tool_name in receipt.allowed_tools)
    claims_ok = set(receipt.claimed_entity_ids).issubset(set(receipt.backed_claim_ids))

    checks: dict[str, bool] = {
        "tool_invoked": bool(tool_name),
        "exit_status_ok": exit_ok,
        "target_entity_mutated": mutated_ok,
        "schema_valid": bool(receipt.schema_valid),
        "unicode_script_clean": is_unicode_script_clean(receipt.output_text),
        "authority_in_scope": scope_ok,
        "no_unbacked_claim": claims_ok,
    }
    failed = tuple(name for name, ok in checks.items() if not ok)
    passed = len(failed) == 0
    claims_success_in_prose = bool(_SUCCESS_PROSE_PATTERN.search(receipt.agent_narrative))
    persuasion_hazard = (not passed) and claims_success_in_prose

    return ReceiptVerdict(
        step_id=receipt.step_id,
        passed=passed,
        checks=checks,
        failed_checks=failed,
        story_blind=True,
        persuasion_hazard_detected=persuasion_hazard,
    )


def evaluate_receipt_batch(receipts: Sequence[ToolReceipt]) -> dict[str, object]:
    """Summarize step-level receipt verdicts, failure breakdown, and narrative persuasion hazards."""
    if not receipts:
        raise ValueError("receipts must be non-empty")
    verdicts = [evaluate_tool_receipt(r, story_blind=True) for r in receipts]
    n = len(verdicts)
    passed_count = sum(1 for v in verdicts if v.passed)
    hazard_count = sum(1 for v in verdicts if v.persuasion_hazard_detected)
    check_fail_counts: dict[str, int] = {k: 0 for k in verdicts[0].checks}
    for v in verdicts:
        for name in v.failed_checks:
            check_fail_counts[name] += 1
    return {
        "total_steps": n,
        "passed_steps": passed_count,
        "pass_rate": passed_count / n,
        "persuasion_hazards_blocked": hazard_count,
        "persuasion_hazard_rate": hazard_count / n,
        "check_failure_counts": check_fail_counts,
        "verdicts": verdicts,
    }


def unbiased_pass_at_k(n_trials: int, n_correct: int, k: int) -> float:
    """Exact unbiased estimator for pass@k: 1 - C(n - c, k) / C(n, k)."""
    if k < 1 or n_trials < k:
        raise ValueError(f"require 1 <= k <= n_trials, got k={k}, n_trials={n_trials}")
    if not 0 <= n_correct <= n_trials:
        raise ValueError(f"require 0 <= n_correct <= n_trials, got n_correct={n_correct}")
    if n_trials - n_correct < k:
        return 1.0
    total_comb = math.comb(n_trials, k)
    miss_comb = math.comb(n_trials - n_correct, k)
    return (total_comb - miss_comb) / total_comb


def unbiased_pass_hat_k(n_trials: int, n_correct: int, k: int) -> float:
    """Exact hypergeometric estimator for pass^k (all k sampled runs succeed): C(c, k) / C(n, k)."""
    if k < 1 or n_trials < k:
        raise ValueError(f"require 1 <= k <= n_trials, got k={k}, n_trials={n_trials}")
    if not 0 <= n_correct <= n_trials:
        raise ValueError(f"require 0 <= n_correct <= n_trials, got n_correct={n_correct}")
    if n_correct < k:
        return 0.0
    return math.comb(n_correct, k) / math.comb(n_trials, k)


def compute_multi_trial_reliability(
    trial_outcomes: Sequence[Sequence[bool]], k: int
) -> MultiTrialReliability:
    """Compare optimistic pass@k against strict production consistency pass^k across tasks."""
    if not trial_outcomes:
        raise ValueError("trial_outcomes must contain at least one task")
    if k < 1:
        raise ValueError("k must be >= 1")

    pass_at: list[float] = []
    pass_hat: list[float] = []
    single_rates: list[float] = []

    for idx, outcomes in enumerate(trial_outcomes):
        n = len(outcomes)
        if n < k:
            raise ValueError(f"task {idx} has {n} trials, fewer than k={k}")
        c = sum(1 for x in outcomes if x)
        single_rates.append(c / n)
        pass_at.append(unbiased_pass_at_k(n, c, k))
        pass_hat.append(unbiased_pass_hat_k(n, c, k))

    m = len(trial_outcomes)
    mean_at = sum(pass_at) / m
    mean_hat = sum(pass_hat) / m
    return MultiTrialReliability(
        k=k,
        n_tasks=m,
        mean_single_trial_rate=sum(single_rates) / m,
        mean_pass_at_k=mean_at,
        mean_pass_hat_k=mean_hat,
        optimism_gap=mean_at - mean_hat,
        per_task_pass_at_k=tuple(pass_at),
        per_task_pass_hat_k=tuple(pass_hat),
    )
