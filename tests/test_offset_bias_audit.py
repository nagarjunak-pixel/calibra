"""Tests for OffsetSplit prior-bias decomposition and /v1/offset-audit."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st

from calibra.api import create_app
from calibra.offset_bias_audit import (
    audit_offset_prior_bias,
    debias_probabilities_with_null_prior,
)


def test_offset_bias_audit_recovers_signal_under_heavy_option_bias() -> None:
    # Judge heavily favors class 0 (75% null prior), distorting borderline class-1 items
    null_probs = np.array([[0.75, 0.25], [0.75, 0.25]])
    obs_probs = np.array(
        [
            [0.88, 0.12],  # true class 0
            [0.62, 0.38],  # true class 1 masked by +0.25 class-0 prior offset!
        ]
    )
    labels = [0, 1]

    rep = audit_offset_prior_bias(obs_probs, null_probs, labels, max_safe_offset=0.06)
    assert rep.n_items == 2
    assert rep.n_classes == 2
    assert rep.prior_bias_hazard is True
    assert rep.max_abs_prior_offset == pytest.approx(0.25)
    assert rep.raw_accuracy == pytest.approx(0.5)
    assert rep.debiased_accuracy == pytest.approx(1.0)


@settings(max_examples=40)
@given(
    n=st.integers(min_value=2, max_value=12),
    c=st.integers(min_value=2, max_value=5),
)
def test_debias_probabilities_forms_valid_simplex(n: int, c: int) -> None:
    rng = np.random.default_rng(n * 31 + c)
    obs = rng.uniform(0.05, 1.0, size=(n, c))
    nul = rng.uniform(0.05, 1.0, size=(3, c))
    deb = debias_probabilities_with_null_prior(obs, nul)
    assert deb.shape == (n, c)
    assert np.all(deb >= 0.0)
    assert np.allclose(deb.sum(axis=1), 1.0)


def test_offset_bias_validation_and_api() -> None:
    valid = np.array([[0.6, 0.4], [0.3, 0.7]])
    with pytest.raises(ValueError, match="shape"):
        audit_offset_prior_bias(np.array([0.5, 0.5]), valid)
    with pytest.raises(ValueError, match="non-negative"):
        audit_offset_prior_bias(np.array([[-0.1, 1.1]]), valid)
    with pytest.raises(ValueError, match="positive"):
        audit_offset_prior_bias(np.array([[0.0, 0.0]]), valid)
    with pytest.raises(ValueError, match="class count"):
        debias_probabilities_with_null_prior(valid, np.array([[0.2, 0.3, 0.5]]))
    with pytest.raises(ValueError, match="class count"):
        audit_offset_prior_bias(valid, np.array([[0.2, 0.3, 0.5]]))
    with pytest.raises(ValueError, match="max_safe_offset"):
        audit_offset_prior_bias(valid, valid, max_safe_offset=1.2)
    with pytest.raises(ValueError, match="labels length"):
        audit_offset_prior_bias(valid, valid, labels=[0])
    with pytest.raises(ValueError, match="labels must lie"):
        audit_offset_prior_bias(valid, valid, labels=[0, 5])

    client = TestClient(create_app())
    r = client.post(
        "/v1/offset-audit",
        json={
            "observed_probs": [[0.85, 0.15], [0.60, 0.40]],
            "null_counterfactual_probs": [[0.75, 0.25]],
            "labels": [0, 1],
        },
    )
    assert r.status_code == 200
    assert r.json()["debiased_accuracy"] == pytest.approx(1.0)

    r_err = client.post(
        "/v1/offset-audit",
        json={
            "observed_probs": [[0.6, 0.4]],
            "null_counterfactual_probs": [[0.2, 0.3, 0.5]],
        },
    )
    assert r_err.status_code == 422
