from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from calibra import __version__
from calibra.api import create_app
from calibra.cli import app as cli_app


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(create_app())


def test_health_and_compare(client: TestClient) -> None:
    assert client.get("/healthz").json() == {"status": "ok", "version": __version__}
    a = [1, 1, 1, 0, 1, 1, 0, 1, 1, 1] * 10
    b = [1, 0, 1, 0, 0, 1, 0, 1, 0, 1] * 10
    r = client.post("/v1/compare", json={"scores_a": a, "scores_b": b, "reps": 2000}).json()
    assert r["mean_diff"] == pytest.approx(0.3) and r["ci"][0] > 0
    assert r["mcnemar"]["only_a"] == 30 and r["mcnemar"]["p_value"] < 1e-6
    assert len(r["wilson_a"]) == 2
    cont = client.post(
        "/v1/compare", json={"scores_a": [0.5, 0.7], "scores_b": [0.4, 0.2], "reps": 200}
    ).json()
    assert "mcnemar" not in cont
    assert client.post("/v1/compare", json={"scores_a": [1], "scores_b": [1, 0]}).status_code == 422


def test_arena_calibration_fdr(client: TestClient) -> None:
    battles = [[0, 1, 1.0]] * 30 + [[1, 2, 1.0]] * 30 + [[0, 2, 1.0]] * 30 + [[0, 1, 0.0]] * 5
    board = client.post("/v1/arena", json={"battles": battles, "names": ["x", "y", "z"], "reps": 20}).json()
    assert [row["model"] for row in board] == ["x", "y", "z"]
    assert board[0]["ci"][0] <= board[0]["rating"] <= board[0]["ci"][1]
    assert client.post("/v1/arena", json={"battles": [[0, 5, 1.0]], "names": ["a", "b"]}).status_code == 422
    cal = client.post(
        "/v1/calibration", json={"confidence": [0.9, 0.8, 0.6, 0.55], "correct": [1, 1, 0, 1], "n_bins": 4}
    ).json()
    assert cal["ece"] >= 0 and cal["brier"] > 0
    assert client.post("/v1/calibration", json={"confidence": [1.4], "correct": [1]}).status_code == 422
    fdr = client.post("/v1/fdr", json={"p_values": [0.001, 0.2, 0.03]}).json()
    assert fdr["rejected"] == [True, False, True]
    assert client.post("/v1/fdr", json={"p_values": [2.0]}).status_code == 422


def test_contamination_and_agreement(client: TestClient) -> None:
    bench = ["compute the derivative of x squared plus three x at x equals two"]
    corpus = [
        "noise words only here",
        "compute the derivative of x squared plus three x at x equals two answer 7",
    ]
    hits = client.post("/v1/contamination", json={"benchmark": bench, "corpus": corpus}).json()
    assert hits and hits[0]["corpus_index"] == 1
    r = client.post(
        "/v1/agreement",
        json={
            "rater_a": ["y", "n", "y"],
            "rater_b": ["y", "n", "n"],
            "verdict_ab": ["A", "A"],
            "verdict_ba": ["B", "A"],
        },
    ).json()
    assert -1 <= r["cohen_kappa"] <= 1 and r["position_bias"]["first_position_wins"] == 1
    assert (
        "position_bias" not in client.post("/v1/agreement", json={"rater_a": ["y"], "rater_b": ["y"]}).json()
    )
    assert client.post("/v1/agreement", json={"rater_a": ["y"], "rater_b": ["y", "n"]}).status_code == 422


def test_cli_compare_and_study(tmp_path: Path) -> None:
    fa, fb = tmp_path / "a.txt", tmp_path / "b.txt"
    fa.write_text("\n".join(["1"] * 80 + ["0"] * 20))
    fb.write_text("\n".join(["1"] * 60 + ["0"] * 40))
    runner = CliRunner()
    res = runner.invoke(cli_app, ["compare", str(fa), str(fb), "--reps", "500"])
    assert res.exit_code == 0, res.stdout
    rep = json.loads(res.stdout)
    assert rep["mean_diff"] == pytest.approx(0.2) and "mcnemar_p" in rep
    fc = tmp_path / "c.txt"
    fc.write_text("0.5\n0.25\n")
    fd = tmp_path / "d.txt"
    fd.write_text("0.1\n0.2\n")
    assert "mcnemar_p" not in json.loads(
        runner.invoke(cli_app, ["compare", str(fc), str(fd), "--reps", "100"]).stdout
    )
    assert runner.invoke(cli_app, ["compare", str(fa), str(fc)]).exit_code != 0
    empty = tmp_path / "e.txt"
    empty.write_text("")
    assert runner.invoke(cli_app, ["compare", str(empty), str(fa)]).exit_code != 0
    out = tmp_path / "out" / "study.json"
    res = runner.invoke(cli_app, ["study", "--quick", "--output", str(out)])
    assert res.exit_code == 0, res.stdout
    report = json.loads(out.read_text())
    assert report["contamination"]["precision"] >= 0.9
    assert all(k["bit_exact"] for k in report["kernels"])
    assert "Calibra validation study" in res.stdout
