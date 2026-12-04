"""FastAPI service exposing Calibra's evaluation statistics."""

from __future__ import annotations

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from calibra import __version__
from calibra.arena import bootstrap_leaderboard
from calibra.calibration import brier_decomposition, expected_calibration_error
from calibra.cross_backend_parity import audit_cross_backend_parity
from calibra.information_partition_judge import audit_information_partition_contamination
from calibra.integrity import cohen_kappa, detect_contamination, position_bias
from calibra.offset_bias_audit import audit_offset_prior_bias
from calibra.receipt_atomic_judge import (
    ToolReceipt,
    compute_multi_trial_reliability,
    evaluate_tool_receipt,
)
from calibra.stats import benjamini_hochberg, mcnemar_exact, paired_bootstrap, wilson_interval
from calibra.vernier_resolution import vernier_rank_audit


class CompareRequest(BaseModel):
    scores_a: list[float] = Field(min_length=1)
    scores_b: list[float] = Field(min_length=1)
    reps: int = Field(default=10_000, ge=100, le=200_000)
    seed: int = 0
    confidence: float = Field(default=0.95, gt=0.0, lt=1.0)


class ArenaRequest(BaseModel):
    battles: list[tuple[int, int, float]] = Field(min_length=1)
    names: list[str] = Field(min_length=2)
    reps: int = Field(default=200, ge=10, le=2000)
    seed: int = 0


class CalibrationRequest(BaseModel):
    confidence: list[float] = Field(min_length=1)
    correct: list[int] = Field(min_length=1)
    n_bins: int = Field(default=15, ge=1, le=100)


class ContaminationRequest(BaseModel):
    benchmark: list[str] = Field(min_length=1)
    corpus: list[str] = Field(min_length=1)
    threshold: float = Field(default=0.5, gt=0.0, le=1.0)


class AgreementRequest(BaseModel):
    rater_a: list[str] = Field(min_length=1)
    rater_b: list[str] = Field(min_length=1)
    verdict_ab: list[str] | None = None
    verdict_ba: list[str] | None = None


class FDRRequest(BaseModel):
    p_values: list[float] = Field(min_length=1)
    q: float = Field(default=0.05, gt=0.0, lt=1.0)


class ReceiptJudgeRequest(BaseModel):
    step_id: str = Field(min_length=1)
    tool_invoked: str | None = None
    http_status: int | None = None
    exit_code: int | None = None
    before_hash: str | None = None
    after_hash: str | None = None
    expect_mutation: bool = True
    schema_valid: bool = True
    output_text: str = ""
    allowed_tools: list[str] = Field(default_factory=list)
    backed_claim_ids: list[str] = Field(default_factory=list)
    claimed_entity_ids: list[str] = Field(default_factory=list)
    agent_narrative: str = ""
    trial_outcomes: list[list[bool]] | None = None
    k: int = Field(default=3, ge=1, le=50)


class VernierRequest(BaseModel):
    score_matrix: list[list[float]] = Field(min_length=2)
    model_names: list[str] = Field(min_length=2)
    bootstrap_reps: int = Field(default=200, ge=20, le=5000)
    confidence: float = Field(default=0.95, gt=0.0, lt=1.0)
    seed: int = 0


class ParityRequest(BaseModel):
    reference_logits: list[list[float]] = Field(min_length=1)
    candidate_logits: list[list[float]] = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=100)


class OffsetAuditRequest(BaseModel):
    observed_probs: list[list[float]] = Field(min_length=1)
    null_counterfactual_probs: list[list[float]] = Field(min_length=1)
    labels: list[int] | None = None
    max_safe_offset: float = Field(default=0.06, gt=0.0, lt=1.0)


class FinQAPartitionRequest(BaseModel):
    ground_truth_determinate: list[int] = Field(min_length=2)
    answer_exposed_verdicts: list[int] = Field(min_length=2)
    answer_masked_verdicts: list[int] = Field(min_length=2)
    calculation_correct: list[int] = Field(min_length=2)
    prose_judge_scores: list[float] = Field(min_length=2)
    executable_math_scores: list[float] = Field(min_length=2)
    max_safe_inflation: float = Field(default=0.08, gt=0.0, lt=1.0)


def create_app() -> FastAPI:
    app = FastAPI(title="Calibra", version=__version__)

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.post("/v1/compare")
    def compare(req: CompareRequest) -> dict[str, object]:
        if len(req.scores_a) != len(req.scores_b):
            raise HTTPException(status_code=422, detail="score lists must be paired (equal length)")
        boot = paired_bootstrap(req.scores_a, req.scores_b, req.reps, req.seed, req.confidence)
        out: dict[str, object] = {
            "n": len(req.scores_a),
            "mean_a": float(np.mean(req.scores_a)),
            "mean_b": float(np.mean(req.scores_b)),
            "mean_diff": boot.mean_diff,
            "ci": [boot.ci.low, boot.ci.high],
            "bootstrap_p": boot.p_value,
        }
        if all(s in (0.0, 1.0) for s in req.scores_a + req.scores_b):
            mc = mcnemar_exact(req.scores_a, req.scores_b)
            n = len(req.scores_a)
            wa = wilson_interval(int(sum(req.scores_a)), n, req.confidence)
            wb = wilson_interval(int(sum(req.scores_b)), n, req.confidence)
            out["mcnemar"] = {"only_a": mc.only_a_correct, "only_b": mc.only_b_correct, "p_value": mc.p_value}
            out["wilson_a"] = [wa.low, wa.high]
            out["wilson_b"] = [wb.low, wb.high]
        return out

    @app.post("/v1/arena")
    def arena(req: ArenaRequest) -> list[dict[str, object]]:
        try:
            lb = bootstrap_leaderboard(req.battles, len(req.names), reps=req.reps, seed=req.seed)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return [
            {
                "rank": r + 1,
                "model": req.names[i],
                "rating": float(lb.ratings[i]),
                "ci": [float(lb.low[i]), float(lb.high[i])],
            }
            for r, i in enumerate(lb.ranking())
        ]

    @app.post("/v1/calibration")
    def calibration(req: CalibrationRequest) -> dict[str, float]:
        try:
            ece = expected_calibration_error(req.confidence, req.correct, req.n_bins)
            ece_mass = expected_calibration_error(req.confidence, req.correct, req.n_bins, "mass")
            bd = brier_decomposition(req.confidence, req.correct, min(req.n_bins, 10))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "ece": ece,
            "ece_equal_mass": ece_mass,
            "brier": bd.brier,
            "reliability": bd.reliability,
            "resolution": bd.resolution,
            "uncertainty": bd.uncertainty,
        }

    @app.post("/v1/contamination")
    def contamination(req: ContaminationRequest) -> list[dict[str, float | int]]:
        hits = detect_contamination(req.benchmark, req.corpus, req.threshold)
        return [
            {
                "benchmark_index": h.benchmark_index,
                "corpus_index": h.corpus_index,
                "estimated_jaccard": h.estimated_jaccard,
                "exact_jaccard": h.exact_jaccard,
                "longest_shared_ngram": h.longest_shared_ngram,
            }
            for h in hits
        ]

    @app.post("/v1/agreement")
    def agreement(req: AgreementRequest) -> dict[str, object]:
        try:
            out: dict[str, object] = {"cohen_kappa": cohen_kappa(req.rater_a, req.rater_b)}
            if req.verdict_ab is not None and req.verdict_ba is not None:
                pb = position_bias(req.verdict_ab, req.verdict_ba)
                out["position_bias"] = {
                    "consistent_rate": pb.consistent_rate,
                    "first_position_wins": pb.first_position_wins,
                    "second_position_wins": pb.second_position_wins,
                    "p_value": pb.p_value,
                }
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return out

    @app.post("/v1/fdr")
    def fdr(req: FDRRequest) -> dict[str, list[float] | list[bool]]:
        try:
            rejected, adjusted = benjamini_hochberg(req.p_values, req.q)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"rejected": [bool(x) for x in rejected], "adjusted": [float(x) for x in adjusted]}

    @app.post("/v1/receipt-judge")
    def receipt_judge(req: ReceiptJudgeRequest) -> dict[str, object]:
        receipt = ToolReceipt(
            step_id=req.step_id,
            tool_invoked=req.tool_invoked,
            http_status=req.http_status,
            exit_code=req.exit_code,
            before_hash=req.before_hash,
            after_hash=req.after_hash,
            expect_mutation=req.expect_mutation,
            schema_valid=req.schema_valid,
            output_text=req.output_text,
            allowed_tools=tuple(req.allowed_tools),
            backed_claim_ids=tuple(req.backed_claim_ids),
            claimed_entity_ids=tuple(req.claimed_entity_ids),
            agent_narrative=req.agent_narrative,
        )
        verdict = evaluate_tool_receipt(receipt, story_blind=True)
        out: dict[str, object] = {
            "step_id": verdict.step_id,
            "passed": verdict.passed,
            "checks": verdict.checks,
            "failed_checks": list(verdict.failed_checks),
            "story_blind": verdict.story_blind,
            "persuasion_hazard_detected": verdict.persuasion_hazard_detected,
        }
        if req.trial_outcomes is not None:
            try:
                rel = compute_multi_trial_reliability(req.trial_outcomes, req.k)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            out["reliability"] = {
                "k": rel.k,
                "mean_pass_at_k": rel.mean_pass_at_k,
                "mean_pass_hat_k": rel.mean_pass_hat_k,
                "optimism_gap": rel.optimism_gap,
            }
        return out

    @app.post("/v1/vernier")
    def vernier(req: VernierRequest) -> dict[str, object]:
        try:
            rep = vernier_rank_audit(
                req.score_matrix,
                req.model_names,
                bootstrap_reps=req.bootstrap_reps,
                confidence=req.confidence,
                seed=req.seed,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "n_models": rep.n_models,
            "n_tasks": rep.n_tasks,
            "minimum_resolvable_rank_step": rep.minimum_resolvable_rank_step,
            "median_neighbor_rank_gap": rep.median_neighbor_rank_gap,
            "over_resolved": rep.over_resolved,
            "unresolved_adjacent_pairs": [list(p) for p in rep.unresolved_adjacent_pairs],
            "pool_reversal_pairs": [list(p) for p in rep.pool_reversal_pairs],
            "entries": [
                {
                    "model": e.model,
                    "nominal_rank": e.nominal_rank,
                    "mean_task_rank": e.mean_task_rank,
                    "rank_ci": [e.rank_ci_low, e.rank_ci_high],
                }
                for e in rep.entries
            ],
        }

    @app.post("/v1/parity")
    def parity(req: ParityRequest) -> dict[str, float | int]:
        try:
            rep = audit_cross_backend_parity(req.reference_logits, req.candidate_logits, top_k=req.top_k)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "n_queries": rep.n_queries,
            "top_k": rep.top_k,
            "top1_flip_rate": rep.top1_flip_rate,
            "topk_set_mismatch_rate": rep.topk_set_mismatch_rate,
            "topk_order_flip_rate": rep.topk_order_flip_rate,
            "bf16_near_tie_hazard_rate": rep.bf16_near_tie_hazard_rate,
            "min_top1_margin": rep.min_top1_margin,
        }

    @app.post("/v1/offset-audit")
    def offset_audit(req: OffsetAuditRequest) -> dict[str, object]:
        try:
            rep = audit_offset_prior_bias(
                req.observed_probs,
                req.null_counterfactual_probs,
                req.labels,
                max_safe_offset=req.max_safe_offset,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "n_items": rep.n_items,
            "n_classes": rep.n_classes,
            "mean_null_prior": list(rep.mean_null_prior),
            "constant_prior_offset": list(rep.constant_prior_offset),
            "max_abs_prior_offset": rep.max_abs_prior_offset,
            "raw_accuracy": rep.raw_accuracy,
            "debiased_accuracy": rep.debiased_accuracy,
            "prior_bias_hazard": rep.prior_bias_hazard,
        }

    @app.post("/v1/finqa-partition")
    def finqa_partition(req: FinQAPartitionRequest) -> dict[str, object]:
        try:
            rep = audit_information_partition_contamination(
                ground_truth_determinate=req.ground_truth_determinate,
                answer_exposed_verdicts=req.answer_exposed_verdicts,
                answer_masked_verdicts=req.answer_masked_verdicts,
                calculation_correct=req.calculation_correct,
                prose_judge_scores=req.prose_judge_scores,
                executable_math_scores=req.executable_math_scores,
                max_safe_inflation=req.max_safe_inflation,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "n_items": rep.n_items,
            "answer_exposure_flip_rate": rep.answer_exposure_flip_rate,
            "exposed_false_determinacy_rate": rep.exposed_false_determinacy_rate,
            "masked_false_determinacy_rate": rep.masked_false_determinacy_rate,
            "false_determinacy_inflation": rep.false_determinacy_inflation,
            "prose_auroc": rep.prose_auroc,
            "executable_math_auroc": rep.executable_math_auroc,
            "auroc_lift": rep.auroc_lift,
            "construct_contamination_hazard": rep.construct_contamination_hazard,
        }

    return app
