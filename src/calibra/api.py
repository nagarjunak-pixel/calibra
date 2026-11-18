"""FastAPI service exposing Calibra's evaluation statistics."""

from __future__ import annotations

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from calibra import __version__
from calibra.arena import bootstrap_leaderboard
from calibra.calibration import brier_decomposition, expected_calibration_error
from calibra.integrity import cohen_kappa, detect_contamination, position_bias
from calibra.stats import benjamini_hochberg, mcnemar_exact, paired_bootstrap, wilson_interval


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

    return app
