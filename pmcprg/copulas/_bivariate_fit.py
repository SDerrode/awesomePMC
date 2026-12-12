"""
pmcprg.copulas._bivariate_fit — IFM fit result, bootstrap, GoF, and diagnostics
for :class:`BivariateLaw`.

Extracted from ``bivariate.py`` to keep that module focused on the joint-law
mechanics (PDF/CDF/sampling/conditional). The methods here drive bootstrap and
cross-validation refits, which create new ``BivariateLaw`` instances via
``BivariateLaw.fit(...)`` — that runtime call is imported lazily inside each
method to avoid the import cycle (``bivariate`` → ``_bivariate_fit`` →
``bivariate``).
"""

from __future__ import annotations

import copy
import logging
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np

from pmcprg._parallel      import map_replicates, resolve_n_jobs
from pmcprg.copulas._fit import FitResult, GoFResult, _empirical_tail_dep, _progress_logger
from pmcprg.plot_style    import DEFAULT_FONT_SIZE as FONT_SIZE
from pmcprg.plot_style    import with_package_style

if TYPE_CHECKING:
    from pmcprg.copulas.bivariate import BivariateLaw

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Joint empirical CDF / Cramér-von Mises statistic
# ---------------------------------------------------------------------------

def _empirical_joint_cdf(data: np.ndarray, points: np.ndarray) -> np.ndarray:
    """F_n(x,y) = (1/n) Σ 1{X_i ≤ x, Y_i ≤ y} evaluated at given points."""
    leq_x = data[:, 0][None, :] <= points[:, 0][:, None]
    leq_y = data[:, 1][None, :] <= points[:, 1][:, None]
    return (leq_x & leq_y).mean(axis=1)


def _joint_cvm_statistic(data: np.ndarray, bivariate: "BivariateLaw") -> float:
    """Cramér-von Mises statistic on the joint: Σ (F_n(x,y) − F_θ(x,y))²."""
    Fn = _empirical_joint_cdf(data, data)
    Ftheta = np.array([bivariate.cdf(data[i]) for i in range(data.shape[0])])
    return float(np.sum((Fn - Ftheta) ** 2))


# ---------------------------------------------------------------------------
# One bootstrap replicate each — top-level so a worker process can unpickle
# them (BivariateFitResult.gof_test / bootstrap_ci with n_jobs, as FR-14).
# The in-process loop calls the very same functions.
# ---------------------------------------------------------------------------

def _joint_gof_replicate(shared, task) -> float:
    """``S*_b`` of :meth:`BivariateFitResult.gof_test`: sample the law, refit, CvM."""
    from pmcprg.copulas.bivariate import BivariateLaw

    boot_law, cop_class, left_family, right_family, method, n_obs = shared
    b, seed = task
    boot_law.set_seed(seed)        # a copy of the user's law, reseeded per replicate
    sample = boot_law.sample(n=n_obs)
    try:
        r_b = BivariateLaw.fit(
            sample, cop_class, left_family, right_family, copula_method=method
        )
        return _joint_cvm_statistic(sample, r_b.bivariate)
    except Exception as e:
        logger.debug("Bootstrap iter %d failed: %s", b, e)
        return float("nan")


def _joint_ci_replicate(shared, task):
    """``(τ*_b, left*_b, right*_b)`` of :meth:`BivariateFitResult.bootstrap_ci`, or ``None``."""
    from pmcprg.copulas.bivariate import BivariateLaw

    data, cop_class, left_family, right_family, method = shared
    b, idx = task
    try:
        r_b = BivariateLaw.fit(
            data[idx], cop_class, left_family, right_family, copula_method=method
        )
        return r_b.copula_fit.tau_k, r_b.left_params, r_b.right_params
    except Exception as e:
        logger.debug("Bootstrap iter %d failed: %s", b, e)
        return None


# ---------------------------------------------------------------------------
# BivariateBootstrapCI
# ---------------------------------------------------------------------------

@dataclass
class BivariateBootstrapCI:
    """Returned by :meth:`BivariateFitResult.bootstrap_ci`."""

    tau_k: tuple[float, float]
    left_params: list[tuple[float, float]]
    right_params: list[tuple[float, float]]
    alpha: float
    B: int
    n_valid: int

    def __repr__(self) -> str:
        lp = ", ".join(f"[{lo:.3f},{hi:.3f}]" for lo, hi in self.left_params)
        rp = ", ".join(f"[{lo:.3f},{hi:.3f}]" for lo, hi in self.right_params)
        return (
            f"BivariateBootstrapCI({100*(1-self.alpha):.0f}%, "
            f"B={self.n_valid}/{self.B}, "
            f"tau_k=[{self.tau_k[0]:.3f},{self.tau_k[1]:.3f}], "
            f"left=[{lp}], right=[{rp}])"
        )


# ---------------------------------------------------------------------------
# BivariateFitResult
# ---------------------------------------------------------------------------

@dataclass
class BivariateFitResult:
    """Returned by :meth:`BivariateLaw.fit`."""

    bivariate:      "BivariateLaw"
    copula_fit:     FitResult
    left_params:    tuple
    right_params:   tuple
    log_likelihood: float       # ∑ log f(x_i, y_i) on the original data
    n_obs:          int
    data:           np.ndarray  # (n, 2) original data, kept for GoF / bootstrap

    @property
    def n_params(self) -> int:
        return len(self.left_params) + len(self.right_params) + self.copula_fit.n_params

    @property
    def aic(self) -> float:
        return 2.0 * self.n_params - 2.0 * self.log_likelihood

    @property
    def bic(self) -> float:
        return self.n_params * np.log(self.n_obs) - 2.0 * self.log_likelihood

    @property
    def aicc(self) -> float:
        """Corrected AIC for small samples: AIC + 2k(k+1)/(n−k−1)."""
        k, n = self.n_params, self.n_obs
        if n - k - 1 <= 0:
            return float("nan")
        return self.aic + 2.0 * k * (k + 1) / (n - k - 1)

    @property
    def hqc(self) -> float:
        """Hannan-Quinn: 2k·log(log n) − 2·loglik."""
        return (
            2.0 * self.n_params * np.log(np.log(self.n_obs)) - 2.0 * self.log_likelihood
        )

    def __repr__(self) -> str:
        cop = self.bivariate.copula.copula_enum.value.LONG_NAME
        lm = self.bivariate.left_margin["dist_name"]
        rm = self.bivariate.right_margin["dist_name"]
        return (
            f"BivariateFitResult(copula={cop!r}, "
            f"left={lm!r}{self.left_params}, "
            f"right={rm!r}{self.right_params}, "
            f"loglik={self.log_likelihood:.2f}, "
            f"AIC={self.aic:.2f}, BIC={self.bic:.2f}, n={self.n_obs})"
        )

    # ------------------------------------------------------------------
    # Goodness-of-fit on the joint (margins + copula)
    # ------------------------------------------------------------------
    def gof_test(self, B: int = 100, seed: int | None = None, *,
                 n_jobs: int | None = None) -> GoFResult:
        """Cramér-von Mises GoF test on the joint distribution.

        Tests H₀: data was generated by the fitted bivariate (margins + copula).
        Bootstrap resamples from the fitted BivariateLaw and refits at each
        iteration — heavier than the copula-only test in :class:`FitResult`,
        but penalises misspecified margins as well.

        ``n_jobs`` — ``None`` (default) or ``1`` runs the replicates in this
        process, ``k > 1`` in ``k`` worker processes, ``-1`` in one per CPU,
        as :meth:`FitResult.gof_test` (audit FR-14). The result is
        **bit-identical for every value**: a replicate draws nothing but its
        sampling seed, the ``b``-th draw of ``default_rng(seed)``, made here
        in replicate order, and the law is reseeded with it before sampling.
        Starting the workers costs about a second; the pool pays only when
        the serial loop takes several seconds (large ``B`` or ``n``, margins
        fitted by numerical MLE). Warnings and log records raised in the
        workers are re-emitted here (:mod:`pmcprg._parallel`).
        """
        n_jobs = resolve_n_jobs(n_jobs)
        try:
            self.bivariate.copula.cdf([0.5, 0.5])
        except NotImplementedError:
            raise NotImplementedError(
                "GoF test requires the copula CDF; not available for "
                f"{self.bivariate.copula.__class__.__name__}."
            )
        rng = np.random.default_rng(seed)
        S_n = _joint_cvm_statistic(self.data, self.bivariate)

        cop_class    = self.copula_fit.copula.__class__
        left_family  = self.bivariate.left_margin["dist"]
        right_family = self.bivariate.right_margin["dist"]
        method       = self.copula_fit.method

        boot_law = copy.copy(self.bivariate)   # reseed a copy, not the user's law
        # One seed per replicate, drawn lazily and in replicate order: the
        # generator is consumed exactly as the historical loop consumed it.
        tasks = ((b, int(rng.integers(0, 2**31 - 1))) for b in range(B))
        stats = np.asarray(map_replicates(
            _joint_gof_replicate, tasks, n_tasks=B, n_jobs=n_jobs or 1,
            shared=(boot_law, cop_class, left_family, right_family, method, self.n_obs),
            on_progress=_progress_logger("Joint GoF bootstrap: %d / %d done", B),
        ), dtype=float)

        valid = ~np.isnan(stats)
        n_valid = int(valid.sum())
        # (1 + #)/(n_valid + 1), never 0 — as CopulaVirt.gof_test (K-7).
        p_value = (float((1 + np.sum(stats[valid] >= S_n)) / (n_valid + 1))
                   if n_valid > 0 else float("nan"))
        return GoFResult(
            statistic=S_n,
            p_value=p_value,
            B=B,
            n_valid_bootstrap=n_valid,
            bootstrap_stats=stats[valid],
        )

    # ------------------------------------------------------------------
    # Bootstrap CI on all parameters (margins + tau_k)
    # ------------------------------------------------------------------
    def bootstrap_ci(
        self, B: int = 500, alpha: float = 0.05, seed: int | None = None, *,
        n_jobs: int | None = None,
    ) -> BivariateBootstrapCI:
        """Non-parametric bootstrap percentile CI on every fitted parameter.

        Resamples (X_i, Y_i) pairs with replacement, refits the entire
        BivariateLaw (margins + copula), and returns (alpha/2, 1-alpha/2)
        quantiles for τ_k and each marginal parameter.

        ``n_jobs`` — ``None`` (default) or ``1`` runs the replicates in this
        process, ``k > 1`` in ``k`` worker processes, ``-1`` in one per CPU,
        as :meth:`FitResult.bootstrap_ci` (audit FR-14). The intervals are
        **bit-identical for every value**: the resampling indices of
        replicate ``b`` are the ``b``-th draw of ``default_rng(seed)``, made
        here, in replicate order, and sent to the worker with the replicate.
        Starting the workers costs about a second; the pool pays only when
        the serial loop takes several seconds. Warnings and log records
        raised in the workers are re-emitted here (:mod:`pmcprg._parallel`).
        """
        n_jobs = resolve_n_jobs(n_jobs)
        rng       = np.random.default_rng(seed)
        cop_class = self.copula_fit.copula.__class__
        left_family  = self.bivariate.left_margin["dist"]
        right_family = self.bivariate.right_margin["dist"]
        method  = self.copula_fit.method
        n_left  = len(self.left_params)
        n_right = len(self.right_params)

        tau_boots   = np.full(B, np.nan)
        left_boots  = np.full((B, n_left),  np.nan)
        right_boots = np.full((B, n_right), np.nan)

        # The indices of each replicate, drawn lazily and in replicate order
        # — the historical consumption of the generator.
        tasks = ((b, rng.integers(0, self.n_obs, size=self.n_obs)) for b in range(B))
        replicates = map_replicates(
            _joint_ci_replicate, tasks, n_tasks=B, n_jobs=n_jobs or 1,
            shared=(self.data, cop_class, left_family, right_family, method),
            on_progress=_progress_logger("Bivariate bootstrap-CI: %d / %d done", B),
        )
        for b, rep in enumerate(replicates):
            if rep is not None:
                tau_boots[b], left_boots[b], right_boots[b] = rep

        valid = ~np.isnan(tau_boots)
        if valid.sum() < 10:
            raise RuntimeError(
                f"Bootstrap failed: only {valid.sum()}/{B} valid replicates."
            )

        q_lo, q_hi = alpha / 2.0, 1.0 - alpha / 2.0
        tau_ci = (
            float(np.quantile(tau_boots[valid], q_lo)),
            float(np.quantile(tau_boots[valid], q_hi)),
        )
        left_ci = [
            (
                float(np.quantile(left_boots[valid, k], q_lo)),
                float(np.quantile(left_boots[valid, k], q_hi)),
            )
            for k in range(n_left)
        ]
        right_ci = [
            (
                float(np.quantile(right_boots[valid, k], q_lo)),
                float(np.quantile(right_boots[valid, k], q_hi)),
            )
            for k in range(n_right)
        ]
        return BivariateBootstrapCI(
            tau_k=tau_ci,
            left_params=left_ci,
            right_params=right_ci,
            alpha=alpha,
            B=B,
            n_valid=int(valid.sum()),
        )

    # ------------------------------------------------------------------
    # K-fold cross-validation log-likelihood
    # ------------------------------------------------------------------
    def cv_loglik(self, K: int = 5, seed: int | None = None) -> float:
        """K-fold CV log-likelihood for the full bivariate model.

        For each fold, both margins (MLE) and the copula are refitted on the
        training set, and ∑ log f(x,y) is accumulated on the held-out test set.
        Higher is better. Cleaner than AIC: penalises overfitting honestly.

        Numerical floor
        ---------------
        When a fitted margin's support excludes some test point (typical for
        ``expon`` / ``triang`` / similar location-shifted families on
        small-N folds), ``log f(x, y) = -∞``. We clip these contributions
        at **-100 nats** rather than ``log(MIN_POSITIVE) ≈ -708``. The choice
        is intentional:
        * -100 keeps the CV score finite and on a comparable scale across
          folds (a single -708 outlier would dominate the sum);
        * -100 still penalises support violations heavily (e^{-100} ≈ 0,
          a fold with several violations clearly loses to its peers);
        * the absolute value of the CV score is rarely used — only the
          relative ranking across competing models matters.
        """
        from pmcprg.copulas.bivariate import BivariateLaw

        if K < 2 or K > self.n_obs:
            raise ValueError(f"K must be in [2, n_obs], got {K} for n={self.n_obs}.")
        rng   = np.random.default_rng(seed)
        idx   = rng.permutation(self.n_obs)
        folds = np.array_split(idx, K)
        cop_class    = self.copula_fit.copula.__class__
        left_family  = self.bivariate.left_margin["dist"]
        right_family = self.bivariate.right_margin["dist"]
        method = self.copula_fit.method

        cv_ll = 0.0
        for k in range(K):
            test_idx  = folds[k]
            train_idx = np.concatenate([folds[j] for j in range(K) if j != k])
            try:
                r_k = BivariateLaw.fit(
                    self.data[train_idx],
                    cop_class,
                    left_family,
                    right_family,
                    copula_method=method,
                )
                for i in test_idx:
                    # Clip −∞ (support violation) at a large negative penalty.
                    # Common when expon/triang's fitted location excludes a test point.
                    log_p = float(r_k.bivariate.log_pdf(self.data[i]))
                    cv_ll += log_p if np.isfinite(log_p) else -100.0
            except Exception as e:
                logger.warning("CV fold %d failed: %s", k, e)
                return float("nan")
        return float(cv_ll)

    # ------------------------------------------------------------------
    # Visual diagnostics
    # ------------------------------------------------------------------
    @with_package_style
    def plot_diagnostics(self, plot_dir: str, prefix: str = "") -> None:
        """6-panel diagnostic plot:
        (0,0) data scatter + fitted joint PDF contours
        (0,1) QQ plot — left margin
        (0,2) lower tail dependence  λ̂_L(u) vs fitted λ_L (on parametric pseudo-obs)
        (1,0) QQ plot — right margin
        (1,1) PP plot of the joint CDF  F_n vs F_θ
        (1,2) upper tail dependence  λ̂_U(u) vs fitted λ_U
        """
        cop_name = self.bivariate.copula.copula_enum.value.LONG_NAME
        n = self.n_obs
        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        fig.suptitle(
            f"Bivariate fit diagnostics  ({cop_name}, n={n})",
            fontsize=FONT_SIZE + 1,
            y=0.995,
        )

        # (0,0) — data over fitted joint PDF
        ax = axes[0, 0]
        # Evaluate the density over the *data's* extent rather than the law's
        # default 5–95 % quantile grid: under a full scatter, that grid left a
        # tenth of the points outside the shaded rectangle, which reads as
        # "the model puts no density here".
        x0, x1 = float(self.data[:, 0].min()), float(self.data[:, 0].max())
        y0, y1 = float(self.data[:, 1].min()), float(self.data[:, 1].max())
        pad_x, pad_y = 0.03 * (x1 - x0), 0.03 * (y1 - y0)
        GXd, GYd = np.meshgrid(
            np.linspace(x0 - pad_x, x1 + pad_x, 160),
            np.linspace(y0 - pad_y, y1 + pad_y, 160),
        )
        Z = np.vectorize(lambda a, b: self.bivariate.pdf([a, b]))(GXd, GYd)
        vmax = float(np.nanpercentile(Z, 95))
        ax.contourf(
            GXd,
            GYd,
            Z,
            # Explicit levels capped at p95 (see pmcprg/copulas/_fit.py): an
            # integer spreads the levels over the raw range of a density that
            # spans decades, collapsing the panel to one flat colour.
            levels=np.linspace(0, max(vmax, 1e-10), 10),
            cmap="Blues",
            alpha=0.45,
            extend="max",
            vmin=0,
            vmax=max(vmax, 1e-10),
        )
        ax.scatter(self.data[:, 0], self.data[:, 1], s=4, alpha=0.6, c="black")
        ax.set_title("Data + fitted joint PDF")
        ax.set_xlabel("x")
        ax.set_ylabel("y")

        pp = (np.arange(1, n + 1) - 0.5) / n

        # (0,1) — left QQ
        ax = axes[0, 1]
        lm = self.bivariate.left_margin
        sx = np.sort(self.data[:, 0])
        tx = lm["dist"].ppf(pp, *lm["params"])
        ax.scatter(tx, sx, s=6, alpha=0.6)
        lo, hi = float(min(tx.min(), sx.min())), float(max(tx.max(), sx.max()))
        ax.plot([lo, hi], [lo, hi], "r--", lw=1)
        ax.set_title(f"Left margin QQ  ({lm['dist_name']})")
        ax.set_xlabel("Theoretical")
        ax.set_ylabel("Empirical")

        # (1,0) — right QQ
        ax = axes[1, 0]
        rm = self.bivariate.right_margin
        sy = np.sort(self.data[:, 1])
        ty = rm["dist"].ppf(pp, *rm["params"])
        ax.scatter(ty, sy, s=6, alpha=0.6)
        lo, hi = float(min(ty.min(), sy.min())), float(max(ty.max(), sy.max()))
        ax.plot([lo, hi], [lo, hi], "r--", lw=1)
        ax.set_title(f"Right margin QQ  ({rm['dist_name']})")
        ax.set_xlabel("Theoretical")
        ax.set_ylabel("Empirical")

        # (1,1) — joint PP plot
        ax = axes[1, 1]
        try:
            self.bivariate.copula.cdf([0.5, 0.5])
            Fn = _empirical_joint_cdf(self.data, self.data)
            Ft = np.array([self.bivariate.cdf(self.data[i]) for i in range(n)])
            ax.scatter(Fn, Ft, s=6, alpha=0.6)
            ax.plot([0, 1], [0, 1], "r--", lw=1)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_aspect("equal")
            ax.set_xlabel("$F_n$ (empirical)")
            ax.set_ylabel(r"$F_\theta$ (fitted)")
            ax.set_title("Joint PP plot")
        except NotImplementedError:
            ax.axis("off")
            ax.text(
                0.5,
                0.5,
                "Joint CDF not available",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )

        # Tail dependence — pseudo-obs via FITTED margin CDFs (parametric)
        u1 = lm["dist"].cdf(self.data[:, 0], *lm["params"])
        u2 = rm["dist"].cdf(self.data[:, 1], *rm["params"])
        uv = np.column_stack([u1, u2])

        u_low  = np.linspace(0.02, 0.30, 25)
        u_high = np.linspace(0.70, 0.98, 25)
        lL_emp = _empirical_tail_dep(uv, u_low,  "lower")
        lU_emp = _empirical_tail_dep(uv, u_high, "upper")
        lL_th, lU_th = self.bivariate.copula.tail_dependence()

        # (0,2) — lower tail
        ax = axes[0, 2]
        ax.plot(u_low, lL_emp, "o-", ms=4, label=r"Empirical $\hat\lambda_L(u)$")
        if not np.isnan(lL_th):
            ax.axhline(
                lL_th,
                color="red",
                ls="--",
                lw=1.2,
                label=rf"Fitted $\lambda_L = {lL_th:.3f}$",
            )
        ax.set_xlabel("u")
        ax.set_ylabel(r"$\lambda_L$")
        ax.set_title("Lower tail dependence")
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=9)

        # (1,2) — upper tail
        ax = axes[1, 2]
        ax.plot(u_high, lU_emp, "o-", ms=4, label=r"Empirical $\hat\lambda_U(u)$")
        if not np.isnan(lU_th):
            ax.axhline(
                lU_th,
                color="red",
                ls="--",
                lw=1.2,
                label=rf"Fitted $\lambda_U = {lU_th:.3f}$",
            )
        ax.set_xlabel("u")
        ax.set_ylabel(r"$\lambda_U$")
        ax.set_title("Upper tail dependence")
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=9)

        plt.tight_layout()
        plt.savefig(
            os.path.join(plot_dir, f"{prefix}BivariateDiagnostics.png"),
            bbox_inches="tight",
        )
        plt.close()
