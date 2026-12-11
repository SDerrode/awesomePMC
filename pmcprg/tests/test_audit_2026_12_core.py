"""Regression tests for the 2026-12 code audit (core findings 5, 7, 9b, 14, 16, 20)."""
import os

import numpy as np
import pytest

from pmcprg.pmc.model import PMCModel
from pmcprg.pmc.simulate import simulate


def _pmc(K=2, tau=0.5):
    return PMCModel.from_dict({
        "model": {"name": "t", "variant": "PMC", "K": K, "N_default": 300},
        "prior": {"p": [[0.45, 0.05], [0.05, 0.45]]},
        "margins": [{"i": 0, "dist": "norm", "params": {"loc": -1.0, "scale": 1.0}},
                    {"i": 1, "dist": "norm", "params": {"loc": 1.0, "scale": 1.0}}],
        "copulas": [{"i": i, "j": j, "name": "Gauss", "tau": tau} for i in (0, 1) for j in (0, 1)],
    })


# --- #5: resource keys of [ice] / [sem] are bounded -------------------------

@pytest.mark.parametrize("key, value", [("gap_nodes", 4097), ("n_starts", 1001),
                                        ("max_iter", 100_001), ("missing_draws", 10_001)])
def test_resource_keys_have_an_upper_bound(key, value):
    from pmcprg.pmc.ice import _parse_ice_cfg
    from pmcprg.pmc.sem import _parse_sem_cfg
    m = _pmc()
    for parse in (_parse_ice_cfg, _parse_sem_cfg):
        with pytest.raises(ValueError, match=key):
            parse(m, {key: value})


def test_gap_nodes_upper_bound_on_direct_calls():
    from pmcprg.pmc.inference import classify
    m = _pmc()
    Y = np.array([0.1, np.nan, -0.3, 0.5])
    with pytest.raises(ValueError, match="gap_nodes"):
        classify(m, Y, gap_nodes=4097)


def test_multistart_workers_capped_at_cpu_count(monkeypatch):
    import pmcprg.pmc._estim_common as ec
    from pmcprg.pmc.ice import ice

    def _no_pool(*a, **k):
        raise AssertionError("a process pool was started on a 1-CPU machine")
    monkeypatch.setattr(os, "cpu_count", lambda: 1)
    monkeypatch.setattr(ec, "ProcessPoolExecutor", _no_pool)
    m = _pmc()
    _, Y = simulate(m, N=100, seed=0)
    ice(m, Y, {"n_starts": 2, "multistart_workers": 8, "max_iter": 2,
               "candidates": ["Gauss"], "fit_margins": False})


# --- #7: a degenerate backward step keeps its conditioning on x_{n+1} -------

def _hmc_dn_underflow():
    m = PMCModel.from_dict({
        "model": {"name": "t", "variant": "HMC-DN", "K": 2},
        "prior": {"A": [[0.9, 0.1], [0.1, 0.9]]},
        "margins": [{"i": k, "dist": "norm", "params": {"loc": 0.0, "scale": 1.0}} for k in (0, 1)],
        "copulas": [{"i": i, "j": j, "name": "Gauss", "tau": 0.95 if i == j == 0 else 0.9}
                    for i in (0, 1) for j in (0, 1)],
    })
    return m, np.array([0.1, -0.2, 0, 0.3, 6, -6, -5.9, -6.1, 0, 0.2])


def _smoothed(m, Y):
    from pmcprg.pmc.inference import backward, forward
    g = forward(m, Y)[0] * backward(m, Y)
    return g / g.sum(axis=1, keepdims=True)


def test_sample_posterior_degenerate_backward_step():
    from pmcprg.pmc.inference import forward, precompute_weights, sample_posterior
    m, Y = _hmc_dn_underflow()
    W, f = precompute_weights(m, Y)
    a, _ = forward(m, Y, W=W, f_pdf=f)
    rng = np.random.default_rng(0)
    X = np.array([sample_posterior(m, Y, rng, W=W, f_pdf=f, alpha_hat=a) for _ in range(2000)])
    np.testing.assert_allclose((X == 0).mean(axis=0), _smoothed(m, Y)[:, 0], atol=0.03)


def test_long_gap_stops_pushing_unchanged_components(monkeypatch):
    """#16: deep in a long gap the forward components stop changing; they are
    not pushed again (the results are the same by construction)."""
    from pmcprg.pmc import gaps
    K = 3
    p = np.full((K, K), 0.02)
    np.fill_diagonal(p, (1.0 - 0.02 * K * (K - 1)) / K)
    m = PMCModel.from_dict({
        "model": {"name": "t", "variant": "PMC", "K": K},
        "prior": {"p": p.tolist()},
        "margins": [{"i": k, "dist": "norm", "params": {"loc": 2.0 * (k - 1), "scale": 1.0}}
                    for k in range(K)],
        "copulas": [{"i": i, "j": j, "name": "Gauss", "tau": 0.8} for i in range(K) for j in range(K)],
    })
    calls = []
    push = gaps._push
    monkeypatch.setattr(gaps, "_push", lambda *a, **k: calls.append(1) or push(*a, **k))
    gaps._gap_proposals(m, [0.3], [np.nan], [1000])
    assert len(calls) < 800          # 999 before; exact fixed point near depth 590


def test_ffbs_degenerate_backward_step():
    """The same through ``gaps._ffbs`` (impute's draws, ICE's E-step)."""
    from pmcprg.pmc import gaps
    m, Y = _hmc_dn_underflow()
    X = gaps.impute(m, Y, n_samples=2000, rng=0).x_samples
    np.testing.assert_allclose((X == 0).mean(axis=0), _smoothed(m, Y)[:, 0], atol=0.03)


# --- #20: input checks --------------------------------------------------------

def test_d1_series_as_a_column():
    from pmcprg.pmc import gaps
    from pmcprg.pmc.ice import ice
    from pmcprg.pmc.inference import classify, precompute_weights
    m = _pmc()
    _, Y = simulate(m, N=80, seed=0)
    Y = Y.astype(float)
    Yg = Y.copy()
    Yg[40:42] = np.nan
    assert classify(m, Y[:, None])[2] == classify(m, Y)[2]
    assert classify(m, Yg[:, None])[2] == classify(m, Yg)[2]
    np.testing.assert_array_equal(precompute_weights(m, Y[:, None])[0], precompute_weights(m, Y)[0])
    np.testing.assert_array_equal(gaps.impute(m, Yg[:, None]).mean, gaps.impute(m, Yg).mean)
    np.testing.assert_array_equal(gaps.forecast(m, Y[:, None], 2).mean, gaps.forecast(m, Y, 2).mean)
    cfg = {"max_iter": 2, "candidates": ["Gauss"]}
    assert ice(m, Y[:, None], cfg)[1].log_liks == ice(m, Y, cfg)[1].log_liks


def test_error_rate_refuses_negative_labels():
    from pmcprg.pmc.inference import error_rate
    with pytest.raises(ValueError, match="non-negative"):
        error_rate(np.array([0, 1, -1, 1]), np.array([0, 1, 1, 1]))


def test_forward_with_W_only():
    from pmcprg.pmc.inference import forward, precompute_weights
    m = _pmc()
    _, Y = simulate(m, N=50, seed=0)
    W, _ = precompute_weights(m, Y)
    a, ll = forward(m, Y, W=W)
    assert ll == forward(m, Y)[1]


# --- #9b: one missing-row mask and one grid dispatch ------------------------

def test_single_missing_mask_and_grid_dispatch():
    from pmcprg.pmc import gaps, ice, inference
    assert gaps.needs_grid is inference.needs_grid
    assert gaps.missing_mask is inference.missing_mask
    assert not hasattr(ice, "_missing_rows_or_none") and not hasattr(inference, "_grid_needed")


# --- #14: the GUI prior table round-trips exactly ---------------------------

def test_prior_table_round_trip_is_exact():
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QApplication
    from pmcprg.pmc.gui.tabs import _PriorTab
    QApplication.instance() or QApplication([])
    p = [[0.5 - 4e-7, 4e-7], [4e-7, 0.5 - 4e-7]]
    m = PMCModel.from_dict({
        "model": {"name": "t", "variant": "PMC-IN", "K": 2},
        "prior": {"p": p},
        "margins": [{"i": k, "dist": "norm", "params": {"loc": float(k), "scale": 1.0}} for k in (0, 1)],
    })
    tab = _PriorTab()
    tab.load(m)
    raw = {}
    tab.save(raw)
    assert raw["prior"]["p"] == m.prior_p.tolist()
