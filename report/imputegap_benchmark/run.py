"""
run.py — gap imputation: awesomePMC (pmcprg) against the imputers of ImputeGAP.

For every scenario × missingness pattern × missing rate × replicate, a series
is masked with the patterns of ``report/missing_benchmark`` (GenGap geometry,
:mod:`pmcprg.missing.patterns`) and every method fills the masked values:

pmcprg — posterior mean E[y_n | y_obs] of :func:`pmcprg.pmc.impute`
    ``pmc_oracle``         the true model (simulated scenarios only: a bound).
    ``pmc_ice_available``  ICE fit on the gapped series (``init = "kmeans"``,
                           ``fit_margins``, ``missing_strategy = "available"``).
    ``pmc_ice_impute``     the same with ``missing_strategy = "impute"``
                           (5 completions per iteration).
    ``pmc_sem_available``  SEM, ``missing_strategy = "available"``, 30 iterations.
    ``hmc_ice_available``  (real series only) ICE with the HMC-IN K=2 template,
                           to show what the copula of the PMC template adds.
    Time = fit + impute.

ImputeGAP — ``imputegap.recovery.imputation.Imputation``, default parameters,
    on the series z-scored with the observed mean and sd (scaled back after):
    mean, linear interpolation, KNN, CDRec, IterativeSVD, SoftImpute, SVT,
    TRMF, MICE, IIM, STMVL, DynaMMo. GROUSE, ROSL, SPIRIT and TKCM need
    Homebrew's armadillo (not installed); MissForest, XGBoost and the
    deep-learning imputers need their heavy extras (not installed). A method
    that raises or returns NaN is recorded with ``status`` and NaN scores.

Scenarios
    ``hmc_in_k2``     HMC-IN Gaussian K=2, univariate (hmc_in_gauss_k2.toml).
    ``pmc_pair_k2``   PMC pair Gaussian margins, Clayton (pmc_pair_gauss_k2.toml).
    ``hmc_mvn_d3``    HMC-IN trivariate Gaussian K=2 (hmc_in_mvn_k2_d3.toml);
                      whole rows are removed (pmcprg does not take partially
                      observed rows), so no imputer can borrow from another
                      channel at a missing time.
    ``climate``       ImputeGAP's ``climate`` dataset, first series, first
                      2000 points (real data, no true model); template
                      pmc_gauss_k2.toml (state margins, Gaussian copulas).

Scores (:mod:`pmcprg.missing.metrics`, on the masked positions): RMSE, MAE;
wall time. Seeds keyed by names as in ``report/missing_benchmark``.

Usage (from the repository root, in the ImputeGAP venv)::

    report/out/imputegap_venv/bin/python report/imputegap_benchmark/run.py --quick
    report/out/imputegap_venv/bin/python report/imputegap_benchmark/run.py --jobs 2
    report/out/imputegap_venv/bin/python report/imputegap_benchmark/run.py --table

Outputs (``report/out/imputegap_benchmark/``, ignored by git): ``runs.csv``,
``summary.csv`` (mean and sd over replicates), ``run_info.json``.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import contextlib  # noqa: E402
import csv  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from importlib.metadata import version  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPORT_DIR = HERE.parent
ROOT = REPORT_DIR.parent
sys.path.insert(0, str(REPORT_DIR / "missing_benchmark"))
sys.path.insert(0, str(REPORT_DIR))

from pmcprg.missing import metrics  # noqa: E402
from pmcprg.pmc import PMCModel, impute, simulate  # noqa: E402
from pmcprg.pmc.ice import ice  # noqa: E402
from pmcprg.pmc.sem import sem  # noqa: E402
from run_benchmark import _fmt, _rate_key, _seed, apply_pattern  # noqa: E402

OUT_DIR = REPORT_DIR / "out" / "imputegap_benchmark"
MODELS_DIR = ROOT / "pmcprg" / "pmc" / "models"

#: scenario → (TOML of the true model / template, simulated?)
SCENARIOS = {
    "hmc_in_k2": ("hmc_in_gauss_k2.toml", True),
    "pmc_pair_k2": ("pmc_pair_gauss_k2.toml", True),
    "hmc_mvn_d3": ("hmc_in_mvn_k2_d3.toml", True),
    "climate": ("pmc_gauss_k2.toml", False),
}
PATTERNS = ("mcar_b1", "mcar_b10", "aligned")
RATES = (0.1, 0.3)
N_OBS = 2000

ICE_CFG = {"init": "kmeans", "fit_margins": True, "max_iter": 50, "missing_draws": 5}
SEM_CFG = {"init": "kmeans", "fit_margins": True, "max_iter": 30,
           "missing_strategy": "available"}

IMPUTEGAP = {  # name → (category, class)
    "mean": ("Statistics", "MeanImpute"),
    "interp_linear": ("Statistics", "Interpolation"),
    "knn": ("Statistics", "KNNImpute"),
    "cdrec": ("MatrixCompletion", "CDRec"),
    "iterative_svd": ("MatrixCompletion", "IterativeSVD"),
    "soft_impute": ("MatrixCompletion", "SoftImpute"),
    "svt": ("MatrixCompletion", "SVT"),
    "trmf": ("MatrixCompletion", "TRMF"),
    "mice": ("MachineLearning", "MICE"),
    "iim": ("MachineLearning", "IIM"),
    "stmvl": ("PatternSearch", "STMVL"),
    "dynammo": ("PatternSearch", "DynaMMo"),
}

COLUMNS = ("scenario", "pattern", "rate", "rep", "method", "family", "status",
           "n_missing", "rmse", "mae", "time_s")


def load_climate() -> np.ndarray:
    import imputegap
    path = Path(imputegap.__file__).parent / "datasets" / "climate.txt"
    return np.loadtxt(path)[:N_OBS, 0]


def make_series(scen: str, rep: int, base_seed: int):
    toml, simulated = SCENARIOS[scen]
    mdl = PMCModel(str(MODELS_DIR / toml))
    if simulated:
        _, Y = simulate(mdl, N=N_OBS, seed=_seed("simulate", base_seed, scen, rep))
        return mdl, np.asarray(Y, dtype=float), True
    Y = load_climate()
    return mdl, (Y - Y.mean()) / Y.std(), False   # template only; z-scored once


def mask_series(Y, pattern, rate, seed):
    """Row-wise mask (a whole row of a multivariate Y goes missing)."""
    _, m = apply_pattern(pattern, Y if Y.ndim == 1 else Y[:, 0], rate, seed)
    m = np.asarray(m, dtype=bool)
    if Y.ndim == 2:
        m = np.repeat(m[:, None], Y.shape[1], axis=1)
    Yg = Y.copy()
    Yg[m] = np.nan
    return Yg, m


def run_imputegap(name, Yg):
    from imputegap.recovery.imputation import Imputation
    cat, cls = IMPUTEGAP[name]
    M = Yg.reshape(Yg.shape[0], -1)
    obs = M[np.isfinite(M)]
    mu, sd = obs.mean(), obs.std()
    imp = getattr(getattr(Imputation, cat), cls)((M - mu) / sd)
    imp.logs = imp.verbose = False
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        imp.impute()
    return (np.asarray(imp.recov_data, dtype=float) * sd + mu).reshape(Yg.shape)


def run_pmc(method, mdl, Yg, seed):
    if method == "pmc_oracle":
        fit = mdl
    elif method == "pmc_sem_available":
        fit, _ = sem(mdl, Yg, dict(SEM_CFG, missing_seed=seed, kmeans_seed=seed))
    else:
        if method == "hmc_ice_available":
            mdl = PMCModel(str(MODELS_DIR / "hmc_in_gauss_k2.toml"))
        strat = "impute" if method == "pmc_ice_impute" else "available"
        fit, _ = ice(mdl, Yg, dict(ICE_CFG, missing_strategy=strat, missing_seed=seed,
                                   kmeans_seed=seed))
    return np.asarray(impute(fit, Yg, quantiles=(), n_samples=0).Y_mean, dtype=float)


@dataclass(frozen=True)
class Task:
    scenario: str
    pattern: str
    rate: float
    rep: int
    base_seed: int


def run_task(t: Task) -> list[dict]:
    logging.disable(logging.WARNING)   # ICE non-monotonicity warnings flood the log
    mdl, Y, simulated = make_series(t.scenario, t.rep, t.base_seed)
    seed = _seed("mask", t.base_seed, t.scenario, t.pattern, _rate_key(t.rate), t.rep)
    Yg, mask = mask_series(Y, t.pattern, t.rate, seed)
    pmc = (["pmc_oracle"] if simulated else []) + [
        "pmc_ice_available", "pmc_ice_impute", "pmc_sem_available"]
    if t.scenario == "climate":
        pmc.append("hmc_ice_available")
    jobs = [(m, "pmcprg") for m in pmc] + [(m, "imputegap") for m in IMPUTEGAP]
    rows = []
    for method, fam in jobs:
        row = {"scenario": t.scenario, "pattern": t.pattern, "rate": t.rate, "rep": t.rep,
               "method": method, "family": fam, "status": "ok",
               "n_missing": int(mask.sum()), "rmse": math.nan, "mae": math.nan}
        t0 = time.perf_counter()
        try:
            filled = (run_pmc(method, mdl, Yg, seed) if fam == "pmcprg"
                      else run_imputegap(method, Yg))
            if not np.all(np.isfinite(filled[mask])):
                row["status"] = "nan-output"
            else:
                row["rmse"] = metrics.rmse(Y, filled, mask)
                row["mae"] = metrics.mae(Y, filled, mask)
        except Exception as e:  # one failing imputer must not stop the others
            row["status"] = f"error:{type(e).__name__}"
        row["time_s"] = time.perf_counter() - t0
        rows.append(row)
    return rows


def summarise(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r["scenario"], r["pattern"], float(r["rate"]), r["method"]),
                          []).append(r)
    out = []
    for (scen, pat, rate, method), rs in groups.items():
        s = {"scenario": scen, "pattern": pat, "rate": rate, "method": method,
             "family": rs[0]["family"], "n_reps": len(rs),
             "n_ok": sum(r["status"] == "ok" for r in rs),
             "status": ";".join(sorted({r["status"] for r in rs}))}
        for c in ("rmse", "mae", "time_s"):
            v = np.array([float(r[c]) for r in rs])
            v = v[np.isfinite(v)]
            s[f"{c}_mean"] = float(v.mean()) if v.size else math.nan
            s[f"{c}_sd"] = float(v.std(ddof=1)) if v.size > 1 else math.nan
        out.append(s)
    return out


def write_csv(path, rows, cols):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            w.writerow([_fmt(r[c]) for c in cols])


def markdown_tables(summary_path: Path, metric: str = "rmse") -> str:
    """One Markdown table per scenario: methods × (pattern, rate), mean ± sd."""
    rows = list(csv.DictReader(open(summary_path)))
    out = []
    for scen in SCENARIOS:
        rs = [r for r in rows if r["scenario"] == scen]
        if not rs:
            continue
        cells = sorted({(r["pattern"], float(r["rate"])) for r in rs},
                       key=lambda c: (PATTERNS.index(c[0]), c[1]))
        methods = list(dict.fromkeys(r["method"] for r in rs))
        best = {c: min((float(r[f"{metric}_mean"]) for r in rs
                        if (r["pattern"], float(r["rate"])) == c
                        and r["method"] != "pmc_oracle"
                        and math.isfinite(float(r[f"{metric}_mean"]))), default=math.nan)
                for c in cells}
        out.append(f"\n**{scen}** — {metric.upper()} (mean ± sd over replicates; "
                   "bold: best non-oracle mean; time: median cell, s)\n")
        out.append("| method | " + " | ".join(f"{p} {int(r * 100)} %" for p, r in cells)
                   + " | time |")
        out.append("|---" * (len(cells) + 2) + "|")
        for m in methods:
            line, times = [], []
            for c in cells:
                r = next(r for r in rs if r["method"] == m
                         and (r["pattern"], float(r["rate"])) == c)
                mu, sd = float(r[f"{metric}_mean"]), float(r[f"{metric}_sd"])
                times.append(float(r["time_s_mean"]))
                if not math.isfinite(mu):
                    line.append(r["status"].replace("error:", ""))
                    continue
                txt = f"{mu:.3f} ± {sd:.3f}"
                if int(r["n_ok"]) < int(r["n_reps"]):
                    txt += f" ({r['n_ok']}/{r['n_reps']})"
                line.append(f"**{txt}**" if mu == best[c] else txt)
            out.append(f"| {m} | " + " | ".join(line) + f" | {np.median(times):.2g} |")
    return "\n".join(out)


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description="pmcprg vs ImputeGAP gap imputation")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--scenarios", default=",".join(SCENARIOS))
    ap.add_argument("--jobs", type=int, default=1, help="worker processes (≤ 2)")
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--quick", action="store_true", help="2 reps, mcar_b10 at 30 %%")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--table", action="store_true",
                    help="print the Markdown tables of an existing summary.csv")
    args = ap.parse_args(argv)
    out = args.out or (OUT_DIR / "quick" if args.quick else OUT_DIR)
    if args.table:
        print(markdown_tables(out / "summary.csv", "rmse"))
        print(markdown_tables(out / "summary.csv", "mae"))
        return 0
    jobs = max(1, min(2, args.jobs))          # memory safety: never more than 2
    reps, pats, rates = ((2, ("mcar_b10",), (0.3,)) if args.quick
                         else (args.reps, PATTERNS, RATES))
    tasks = [Task(s, p, r, k, args.seed) for s in args.scenarios.split(",")
             for p in pats for r in rates for k in range(reps)]
    out.mkdir(parents=True, exist_ok=True)
    logging.info("%d tasks, %d job(s) → %s", len(tasks), jobs, out)
    rows, t0 = [], time.perf_counter()
    with open(out / "runs.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        ex = ProcessPoolExecutor(max_workers=jobs) if jobs > 1 else None
        try:
            for i, task_rows in enumerate(ex.map(run_task, tasks) if ex else map(run_task, tasks)):
                for r in task_rows:
                    w.writerow([_fmt(r[c]) for c in COLUMNS])
                fh.flush()
                rows.extend(task_rows)
                logging.info("%d/%d %s", i + 1, len(tasks), tasks[i])
        finally:
            if ex:
                ex.shutdown(wait=True, cancel_futures=True)
    summary = summarise(rows)
    write_csv(out / "summary.csv", summary, list(summary[0]))
    info = {"reps": reps, "patterns": list(pats), "rates": list(rates), "n_obs": N_OBS,
            "seed": args.seed, "jobs": jobs, "wall_time_s": round(time.perf_counter() - t0, 1),
            "python": platform.python_version(), "numpy": np.__version__,
            "imputegap": version("imputegap"), "awesomepmc": version("awesomepmc"),
            "scipy": version("scipy"), "scikit-learn": version("scikit-learn")}
    (out / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    logging.info("done in %.0f s", info["wall_time_s"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
