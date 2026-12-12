"""ICE config key ``symmetrize_prior`` — the prior M-step without (p̂ + p̂ᵀ)/2.

By default ICE symmetrises ξ̄ (SR-PMC, ``ice._m_step_prior``). For an HMC whose
transition A is not reversible (K ≥ 3, e.g. a cyclic chain) that biases Â
towards the reversible chain; ``symmetrize_prior = false`` keeps ξ̄ as is. The
PMC variants store the joint p, which the package requires symmetric, so the
key is refused there.
"""

from __future__ import annotations

import numpy as np
import pytest

from pmcprg.pmc import PMCModel, ice, simulate
from pmcprg.pmc.ice import _snapshot_prior_p

CYCLIC_A = [[0.80, 0.15, 0.05], [0.05, 0.80, 0.15], [0.15, 0.05, 0.80]]


def _hmc_cyclic() -> PMCModel:
    return PMCModel.from_dict({
        "model": {"name": "cyclic", "variant": "HMC-IN", "K": 3, "N_default": 800},
        "prior": {"A": CYCLIC_A},
        "margins": [{"i": i, "dist": "norm", "params": {"loc": m, "scale": 1.0}}
                    for i, m in enumerate((-2.0, 0.0, 2.0))],
    })


def _antisym(p: np.ndarray) -> float:
    return float(np.abs(p - p.T).max())


def test_unsymmetrised_prior_recovers_a_non_reversible_chain():
    true = _hmc_cyclic()
    _, Y = simulate(true, N=800, seed=0)
    cfg = {"max_iter": 15, "fit_margins": False}
    fit_sym, _ = ice(true, Y, cfg)
    fit_raw, _ = ice(true, Y, {**cfg, "symmetrize_prior": False})
    target = _antisym(_snapshot_prior_p(true))            # 0.1 / 3 ≈ 0.033
    assert _antisym(_snapshot_prior_p(fit_sym)) < 1e-12   # default: reversible Â
    assert abs(_antisym(_snapshot_prior_p(fit_raw)) - target) < 0.4 * target


def test_refused_on_pmc_variants_and_non_bool():
    pmc = PMCModel.from_dict({
        "model": {"name": "p", "variant": "PMC-IN", "K": 2, "N_default": 50},
        "prior": {"p": [[0.4, 0.1], [0.1, 0.4]]},
        "margins": [{"i": i, "dist": "norm", "params": {"loc": m, "scale": 1.0}}
                    for i, m in enumerate((-1.0, 1.0))],
    })
    Y = simulate(pmc, N=50, seed=0)[1]
    with pytest.raises(ValueError, match="symmetrize_prior"):
        ice(pmc, Y, {"max_iter": 2, "symmetrize_prior": False})
    with pytest.raises(ValueError, match="symmetrize_prior"):
        ice(_hmc_cyclic(), Y, {"max_iter": 2, "symmetrize_prior": "no"})
