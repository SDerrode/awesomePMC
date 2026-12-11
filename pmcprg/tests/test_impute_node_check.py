"""``impute(check_nodes=...)``: convergence of the posterior laws of the missing values.

``quad_error`` covers log p(y_obs) only; inside a long leading gap the
posterior can be coarse while the log-likelihood is exact. ``check_nodes``
recomputes the posterior node masses at G_ref and compares them with the
definitions of ``forecast(check_nodes=...)`` (:class:`NodeCheck`), row by
row over the missing rows. Checked here: the imputation is the same bit for
bit with the check on or off; a strongly dependent series at few nodes is
flagged with its own WARNING, weak dependence passes quietly; the numbers
equal a recomputation from two imputations; the exact variants are not
recomputed; the argument checks are forecast's.
"""
from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

import numpy as np
import pytest

from pmcprg.pmc import NodeCheck, PMCModel, gaps
from pmcprg.tests.test_forecast_node_check import (
    STUDY_QUAD_PREFIX, STUDY_QUAD_RES, Y_GAPS, _pair_model, _state_model,
    _study_node_law_quantiles, cold_caches)  # noqa: F401  (cold_caches: a fixture)

REPO = Path(__file__).resolve().parents[2]
LOGGER = "pmcprg.pmc.gaps"
#: A leading gap of 6 rows, an interior run of 3 and a trailing one of 2.
Y_LEAD = np.r_[np.full(6, np.nan), [0.1, 0.15, 0.2], np.full(3, np.nan),
               [0.3, 0.25, 0.4, 0.5], np.full(2, np.nan)]


def _imp_warnings(records):
    return [r.getMessage() for r in records
            if r.name == LOGGER and r.levelno == logging.WARNING
            and r.getMessage().startswith("Imputation not stable in gap_nodes")]


def _assert_same(a, b):
    for f in dataclasses.fields(a):
        if f.name == "node_check":
            continue
        va, vb = getattr(a, f.name), getattr(b, f.name)
        if isinstance(va, np.ndarray) or isinstance(vb, np.ndarray):
            assert np.array_equal(va, vb, equal_nan=True), f.name
        else:
            assert va == vb, f.name


def test_imputation_is_bit_identical_with_the_check_on_or_off(cold_caches):  # noqa: F811
    m = _pair_model(0.99)
    off = gaps.impute(m, Y_LEAD, gap_nodes=16, n_samples=3, rng=1)
    cold_caches()
    on = gaps.impute(m, Y_LEAD, gap_nodes=16, n_samples=3, rng=1, check_nodes=True)
    assert off.node_check is None and isinstance(on.node_check, NodeCheck)
    _assert_same(off, on)
    _assert_same(off, gaps.impute(m, Y_LEAD, gap_nodes=16, n_samples=3, rng=1))   # warm caches


def test_strong_dependence_at_few_nodes_is_flagged(caplog):
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        c = gaps.impute(_pair_model(0.99), Y_LEAD, gap_nodes=16, check_nodes=True).node_check
    assert (c.gap_nodes, c.gap_nodes_ref) == (16, 32) and not c.converged
    msgs = _imp_warnings(caplog.records)
    assert len(msgs) == 1
    assert "gap_nodes = 16 to 32" in msgs[0] and "posterior means" in msgs[0]
    assert "Increase gap_nodes." in msgs[0] and "not converged" not in msgs[0]
    assert not msgs[0].startswith(STUDY_QUAD_PREFIX)
    assert not any(rx.search(msgs[0]) for rx in STUDY_QUAD_RES)


def test_weak_dependence_at_the_default_nodes_passes_quietly(caplog):
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        c = gaps.impute(_state_model(0.3), Y_GAPS, check_nodes=True).node_check
    assert c.converged and (c.gap_nodes, c.gap_nodes_ref) == (64, 128)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


@pytest.mark.parametrize("model, G", [(_pair_model(0.99), 16), (_state_model(0.3), 32)],
                         ids=["strong_G16", "weak_G32"])
def test_numbers_equal_a_recomputation_from_two_imputations(model, G):
    c = gaps.impute(model, Y_LEAD, gap_nodes=G, check_nodes=True).node_check
    a = gaps.impute(model, Y_LEAD, gap_nodes=G, quantiles=(0.5,))
    b = gaps.impute(model, Y_LEAD, gap_nodes=2 * G, quantiles=(0.5,))
    worst = max(float(np.max(np.abs(a.sd - b.sd) / b.sd)),
                float(np.max(np.abs(a.mean - b.mean) / b.sd)))
    qa = _study_node_law_quantiles(a.grid_nodes, a.grid_mass, (0.025, 0.975))
    qb = _study_node_law_quantiles(b.grid_nodes, b.grid_mass, (0.025, 0.975))
    assert c.mean_sd == worst
    assert c.tails == float(np.max(np.abs(qa - qb) / b.sd[:, None]))


def test_exact_variant_and_argument_checks(monkeypatch):
    m = PMCModel(REPO / "pmcprg" / "pmc" / "models" / "hmc_in_gauss_k2.toml")
    Y = np.random.default_rng(0).standard_normal(12)
    Y[3] = np.nan
    monkeypatch.setattr(gaps, "_run_chain", lambda *a, **k: 1 / 0)
    assert gaps.impute(m, Y, gap_nodes=32, check_nodes=48).node_check == NodeCheck(
        gap_nodes=32, gap_nodes_ref=48, mean_sd=0.0, tails=0.0, converged=True)
    for bad, err in ((32, ValueError), (8, ValueError), (64.0, TypeError)):
        with pytest.raises(err, match="check_nodes"):
            gaps.impute(m, Y, gap_nodes=32, check_nodes=bad)
