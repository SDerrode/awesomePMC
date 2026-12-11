"""Regression tests for the 2026-12 code audit (findings 1-3)."""
import numpy as np
import pytest
from scipy import stats

from pmcprg.pmc.ice import _margin_candidate_fits
from pmcprg.pmc.inference import classify
from pmcprg.pmc.model import PMCModel
from pmcprg.pmc.simulate import simulate


def _pmc(family="Gauss", p=((0.45, 0.05), (0.05, 0.45)), dist="norm", K=2, tau=0.5):
    return PMCModel.from_dict({
        "model": {"name": "t", "variant": "PMC", "K": K, "N_default": 300},
        "prior": {"p": [list(r) for r in p]},
        "margins": [{"i": 0, "dist": dist, "params": {"loc": -1.0, "scale": 1.0}},
                    {"i": 1, "dist": "norm", "params": {"loc": 1.0, "scale": 1.0}}],
        "copulas": [{"i": i, "j": j, "name": family, "tau": tau} for i in (0, 1) for j in (0, 1)],
    })


def test_gice_fits_a_family_with_shape_parameters():
    """Audit #1: the start point of a shaped family (Student t) dropped its
    shape, so its weighted MLE failed and `norm` always won."""
    y = stats.t(df=3).rvs(2000, random_state=1)
    blk = {"dist": "norm", "params": {"loc": 0.0, "scale": 1.0}, "candidates": ["norm", "t"]}
    fits, scores = _margin_candidate_fits(blk, y, np.ones_like(y), "aic")
    by = {f["dist"]: f for f in fits}
    assert "t" in by and np.isfinite(by["t"]["log_lik"])
    assert by["t"]["log_lik"] > by["norm"]["log_lik"]
    assert fits[int(np.argmax(scores))]["dist"] == "t"


@pytest.mark.parametrize("family, tau", [("SBB1", 0.5), ("BB190", -0.5), ("BB1270", -0.5)])
def test_bb1_derived_families_classify_through_a_gap(family, tau):
    """Audit #2: inv_h of the BB1 kernel needed > 100 Brent iterations at the
    extreme Gauss-Hermite levels of the gap quadrature."""
    m = _pmc(family, tau=tau)
    _, Y = simulate(m, N=300, seed=2)
    Y = Y.astype(float)
    Y[100:102] = np.nan
    _, _, ll = classify(m, Y)
    assert np.isfinite(ll)


@pytest.mark.parametrize("raw_p", [((0.6, -0.1), (-0.1, 0.6)), ((0.5, np.nan), (0.25, 0.25))])
def test_negative_or_non_finite_pmc_prior_is_refused(raw_p):
    """Audit #3: p summing to 1 with a negative entry used to load."""
    with pytest.raises(ValueError, match="non-negative"):
        _pmc(p=raw_p)


def test_negative_transition_matrix_is_refused():
    with pytest.raises(ValueError, match="non-negative"):
        PMCModel.from_dict({
            "model": {"name": "t", "variant": "HMC-IN", "K": 2},
            "prior": {"A": [[1.2, -0.2], [0.3, 0.7]]},
            "margins": [{"i": 0, "dist": "norm", "params": {"loc": 0.0, "scale": 1.0}},
                        {"i": 1, "dist": "norm", "params": {"loc": 1.0, "scale": 1.0}}],
        })


def test_non_integer_K_is_refused():
    with pytest.raises(ValueError, match="integer"):
        _pmc(K=2.9)


def test_margin_dist_must_be_a_distribution():
    with pytest.raises(ValueError, match="distribution"):
        _pmc(dist="ttest_ind")
