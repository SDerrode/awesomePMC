"""
_empirical.py — empirical-copula helpers shared by the bivariate CvM tests.

Private. Used by :mod:`pmcprg.diagnostics.exchangeability`,
:mod:`pmcprg.diagnostics.radial_symmetry` and
:mod:`pmcprg.diagnostics.rosenblatt`, which used to carry identical copies
of these functions (audit 2026-12 #18).

Everything below operates on pseudo-observations already in (0, 1); ``u, v``
is always the observed sample the linearisation is built from, ``uq, vq`` the
(possibly different) points it is evaluated at.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import rankdata

from pmcprg.diagnostics.dependent_multiplier import draw_multipliers
from pmcprg.numerics import EPS_MINUS_ONE, ONE_MINUS_EPS


def _check_finite(name: str, x: np.ndarray, y: np.ndarray) -> None:
    """Raise on NaN/inf: ranks would silently treat them as ordinary values
    (audit 2026-12 #6: one NaN gave exchangeability T=0, p=1)."""
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError(f"{name}: x and y contain NaN or inf; drop or impute them first.")


def _pseudo_obs(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(x)
    u = rankdata(x, method="average") / (n + 1)
    v = rankdata(y, method="average") / (n + 1)
    return u, v


#: Query rows per block in the ``O(m n)`` evaluations below (audit 2026-12
#: #10): peak memory ``O(_BLOCK · n)`` instead of ``O(n²)``. Every row is
#: computed exactly as before, so the results are bit-identical.
_BLOCK = 512


def _row_blocks(m: int):
    return (slice(s, min(s + _BLOCK, m)) for s in range(0, m, _BLOCK))


def _empirical_copula_at(u_query: np.ndarray, v_query: np.ndarray,
                          u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """``C_n(u_query_k, v_query_k)`` for every query point, vectorised as
    ``(block, n)`` boolean matrices — see :func:`pmcprg.diagnostics.mks._mecdf_batch`
    for the same pattern, one dimension specialised to ``d = 2``."""
    out = np.empty(u_query.size)
    for sl in _row_blocks(u_query.size):
        le_u = u[None, :] <= u_query[sl, None]
        le_v = v[None, :] <= v_query[sl, None]
        out[sl] = (le_u & le_v).mean(axis=1)
    return out


def _kernel_times(kernel_rows, m: int, xi: np.ndarray) -> np.ndarray:
    """``K @ xi`` for an ``(m, n)`` kernel whose rows ``sl`` are built on the
    fly by ``kernel_rows(sl)`` — ``K`` is never held whole (audit 2026-12 #10)."""
    out = np.empty((m, xi.shape[1]))
    for sl in _row_blocks(m):
        out[sl] = kernel_rows(sl) @ xi
    return out


def _fit_gaussian_surrogate(tau_hat: float):
    from pmcprg.copulas import CopulaGaussian
    tau = max(EPS_MINUS_ONE, min(ONE_MINUS_EPS, float(tau_hat)))
    return CopulaGaussian(tau_k=tau)


def _empirical_copula_partials(
    u: np.ndarray, v: np.ndarray, uq: np.ndarray, vq: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Plug-in estimates of ``∂C_n/∂u`` and ``∂C_n/∂v`` at ``(uq, vq)``.

    Central finite difference with bandwidth ``h = min(0.5, n^{-1/2})``
    (Rémillard & Scaillet 2009; Kojadinovic & Yan 2011 use the same order for
    this plug-in), one-sided within ``h`` of the boundary by construction:
    clipping the shifted argument to ``[0, 1]`` and dividing by the *actual*
    (possibly shrunk) step reduces to a one-sided difference there without a
    separate branch, exactly the trick :mod:`pmcprg.copulas._stderr` uses for
    its own central differences near a boundary.
    """
    n = u.size
    h = min(0.5, 1.0 / math.sqrt(n))
    u_hi, u_lo = np.minimum(uq + h, 1.0), np.maximum(uq - h, 0.0)
    v_hi, v_lo = np.minimum(vq + h, 1.0), np.maximum(vq - h, 0.0)
    dC_du = (_empirical_copula_at(u_hi, vq, u, v)
             - _empirical_copula_at(u_lo, vq, u, v)) / (u_hi - u_lo)
    dC_dv = (_empirical_copula_at(uq, v_hi, u, v)
             - _empirical_copula_at(uq, v_lo, u, v)) / (v_hi - v_lo)
    return dC_du, dC_dv


def _multiplier_kernel(
    u: np.ndarray, v: np.ndarray, uq: np.ndarray, vq: np.ndarray,
) -> np.ndarray:
    """``K`` such that ``α_n^ξ(uq, vq) = K @ ξ / √n`` (radial_symmetry's
    module docstring).

    Returns an ``(m, n)`` matrix, ``m = uq.size``. Built once per observed
    sample; every bootstrap replicate then only needs a fresh ``ξ`` and one
    matrix–vector product.
    """
    Cn_q = _empirical_copula_at(uq, vq, u, v)                     # (m,)
    dC_du, dC_dv = _empirical_copula_partials(u, v, uq, vq)       # (m,)
    le_u = (u[None, :] <= uq[:, None]).astype(float)              # (m, n)
    le_v = (v[None, :] <= vq[:, None]).astype(float)              # (m, n)
    indicator = le_u * le_v
    K = (indicator - Cn_q[:, None]
         - dC_du[:, None] * (le_u - uq[:, None])
         - dC_dv[:, None] * (le_v - vq[:, None]))
    return K


def _paired_multiplier_draws(
    u: np.ndarray, v: np.ndarray, uq: np.ndarray, vq: np.ndarray, *, B: int, seed: int,
    multiplier: str, block_length: int = 1, block_kernel: str = "bartlett",
) -> np.ndarray:
    """``T_n^ξ = mean_i [α_n^ξ(q_i) − α_n^ξ(q_{n+i})]²`` for ``B`` multiplier
    replicates at once — the multiplier bootstrap of exchangeability and of
    radial symmetry, which differ only in the ``2n`` query points
    ``(uq, vq)``: the observed pairs, then their transpose or reflection.

    Cost: one ``(2n × n) @ (n × B)`` product for all ``B`` replicates, the
    ``(2n × n)`` kernel built block by block (``O(n²)`` time, ``O(n)``
    memory) — no resampling, no rank recomputation, no refit.
    ``block_length > 1`` makes the ``ξ`` serially dependent (FR-5); the
    kernel is untouched.
    """
    n = u.size
    rng = np.random.default_rng(seed)
    xi = draw_multipliers(n, B, rng, multiplier,
                          block_length=block_length, kernel=block_kernel)  # (n, B)
    alpha = _kernel_times(lambda sl: _multiplier_kernel(u, v, uq[sl], vq[sl]),
                          uq.size, xi) / math.sqrt(n)  # (2n, B)
    diff = alpha[:n, :] - alpha[n:, :]                 # (n, B): √n D_n^ξ(û_i, v̂_i)
    return np.mean(diff ** 2, axis=0)                  # (B,): T_n^ξ
