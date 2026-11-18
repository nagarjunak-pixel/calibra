"""``calibra`` command-line interface."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from calibra.api import create_app
from calibra.stats import mcnemar_exact, paired_bootstrap
from calibra.study import run_study

app = typer.Typer(
    name="calibra",
    help="Calibra: statistically rigorous LLM evaluation.",
    add_completion=False,
    no_args_is_help=True,
)
console = Console()


def _read_scores(path: Path) -> list[float]:
    values = [float(line) for line in path.read_text(encoding="utf-8").split() if line.strip()]
    if not values:
        raise typer.BadParameter(f"{path} contains no scores")
    return values


@app.command("compare")
def compare_cmd(
    file_a: Path = typer.Argument(..., help="Per-item scores of model A (one number per line)"),
    file_b: Path = typer.Argument(..., help="Per-item scores of model B, same item order"),
    reps: int = typer.Option(10_000, min=100),
    seed: int = typer.Option(0),
) -> None:
    """Paired bootstrap CI (and exact McNemar for 0/1 scores) for mean(A) - mean(B)."""
    a, b = _read_scores(file_a), _read_scores(file_b)
    if len(a) != len(b):
        raise typer.BadParameter("score files must have the same number of items")
    boot = paired_bootstrap(a, b, reps=reps, seed=seed)
    report: dict[str, object] = {
        "n": len(a),
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_diff": boot.mean_diff,
        "ci95": [boot.ci.low, boot.ci.high],
        "bootstrap_p": boot.p_value,
    }
    if all(x in (0.0, 1.0) for x in a + b):
        mc = mcnemar_exact(a, b)
        report["mcnemar_p"] = mc.p_value
        report["discordant"] = [mc.only_a_correct, mc.only_b_correct]
    typer.echo(json.dumps(report, indent=2))


@app.command("study")
def study_cmd(
    quick: bool = typer.Option(False, help="Fewer Monte-Carlo trials (CI smoke run)"),
    output: Path | None = typer.Option(None, help="Write the JSON report here"),
) -> None:
    """Run the validation study: every method checked against data with known ground truth."""
    r = run_study(quick=quick)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")
    t = Table(title="Calibra validation study (synthetic data with known truth)")
    t.add_column("Method", style="cyan")
    t.add_column("Check")
    t.add_column("Result", justify="right", style="green")
    t.add_row("Wilson 95% interval", "coverage (n=50, p=0.9)", f"{r['wilson_95_coverage']:.3f}")
    t.add_row(
        "Exact McNemar",
        "type-I error @ α=0.05 / power (Δ=0.07, n=400)",
        f"{r['mcnemar']['type_i_error']:.3f} / {r['mcnemar']['power_delta_0.07']:.3f}",
    )
    t.add_row("Paired bootstrap 95% CI", "coverage of true Δ", f"{r['paired_bootstrap_95_coverage']:.3f}")
    ar = r["arena"]
    t.add_row(
        "Bradley-Terry (8 models, 6k battles)",
        "Spearman / max |err| (Elo)",
        f"{ar['spearman']:.3f} / {ar['max_abs_error']:.1f}",
    )
    t.add_row(
        "Arena bootstrap CIs",
        "true ratings covered / mean width",
        f"{ar['ci_coverage_of_true_ratings']:.3f} / {ar['mean_ci_width']:.1f}",
    )
    irt = r["irt"]
    t.add_row(
        "2PL IRT",
        "Spearman θ / difficulty",
        f"{irt['theta_spearman']:.3f} / {irt['difficulty_spearman']:.3f}",
    )
    t.add_row(
        f"IRT anchors ({irt['anchors']:.0f} of {irt['items']:.0f} items)",
        "accuracy MAE: IRT anchors vs random subset",
        f"{irt['irt_anchor_mae']:.4f} vs {irt['random_subset_mae']:.4f}",
    )
    cal = r["calibration"]
    t.add_row(
        "Temperature scaling",
        f"T fitted (true {cal['true_temperature']}) / ECE before → after",
        f"{cal['fitted_temperature']:.2f} / {cal['ece_before']:.3f} → {cal['ece_after']:.3f}",
    )
    con = r["contamination"]
    t.add_row(
        "MinHash-LSH contamination",
        f"precision / recall ({con['injected']:.0f} leaks)",
        f"{con['precision']:.3f} / {con['recall']:.3f}",
    )
    console.print(t)
    kt = Table(title=f"Native kernels ({r['native_backend']}) vs NumPy twins")
    for col in ("kernel", "native ms", "numpy ms", "speedup", "bit-exact"):
        kt.add_column(col)
    for k in r["kernels"]:
        kt.add_row(
            k["kernel"],
            f"{k['native_ms']:.2f}",
            f"{k['numpy_ms']:.2f}",
            f"{k['speedup']:.1f}x",
            str(k["bit_exact"]),
        )
    console.print(kt)


@app.command("serve")
def serve_cmd(host: str = "127.0.0.1", port: int = 8097) -> None:  # pragma: no cover - blocking
    """Serve the HTTP API."""
    uvicorn.run(create_app(), host=host, port=port)


if __name__ == "__main__":  # pragma: no cover
    app()
