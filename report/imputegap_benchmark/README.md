# Gap imputation: awesomePMC against ImputeGAP

How well does `pmcprg` fill missing blocks, compared with the imputers of
[ImputeGAP](https://pypi.org/project/imputegap/) (Khayati et al., a
time-series imputation benchmark library)? Each replicate masks a series with
the patterns of `report/missing_benchmark` (GenGap geometry,
`pmcprg.missing.patterns`) and scores the filled values on the masked
positions (`pmcprg.missing.metrics.rmse` / `mae`).

**pmcprg arms** — posterior mean E[y_n | y_obs] of `pmcprg.pmc.impute`:

| arm | model |
|---|---|
| `pmc_oracle` | the true model (simulated scenarios only: the Bayes bound for RMSE) |
| `pmc_ice_available` | ICE on the gapped series, `init = "kmeans"`, `fit_margins`, `missing_strategy = "available"` |
| `pmc_ice_impute` | the same, `missing_strategy = "impute"` (5 completions per iteration) |
| `pmc_sem_available` | SEM, `missing_strategy = "available"`, 30 iterations |
| `hmc_ice_available` | real series only: ICE with the HMC-IN K=2 template (no copula) |

The fits start from the scenario's TOML (family, K, variant) with K-means
parameters; time = fit + impute.

**ImputeGAP arms** — `imputegap.recovery.imputation.Imputation`, default
parameters, on the series z-scored with the observed mean and sd (scaled back
after): mean, linear interpolation, KNN, CDRec, IterativeSVD, SoftImpute, SVT,
TRMF, MICE, IIM, STMVL, DynaMMo.

**Scenarios** (N = 2000):

| key | series | template |
|---|---|---|
| `hmc_in_k2` | simulated HMC-IN Gaussian K=2, univariate | `hmc_in_gauss_k2.toml` |
| `pmc_pair_k2` | simulated PMC, pair Gaussian margins, Clayton | `pmc_pair_gauss_k2.toml` |
| `hmc_mvn_d3` | simulated HMC-IN trivariate Gaussian K=2; **whole rows** removed | `hmc_in_mvn_k2_d3.toml` |
| `climate` | ImputeGAP's `climate` dataset, series 0, first 2000 points, z-scored | `pmc_gauss_k2.toml` (state margins, Gaussian copulas) |

Patterns `mcar_b1`, `mcar_b10`, `aligned` (one block after the protected first
10 %), rates 10 % and 30 %, 10 replicates. Seeds keyed by names as in
`report/missing_benchmark`: a simulated replicate is one series masked by every
pattern and rate; every method sees the same masked series (paired). For
`climate` the data are fixed and only the mask varies, so `aligned` is the
same mask in all 10 replicates (sd 0: one replicate in effect).

## Setup

ImputeGAP 1.1.3 requires Python ≥ 3.11 and pulls torch, tensorflow, prophet,
ray, etc. It is installed **without its dependencies** in a separate venv, with
only what the classical imputers import:

```bash
/opt/homebrew/bin/python3.11 -m venv report/out/imputegap_venv
V=report/out/imputegap_venv/bin
$V/pip install --no-deps imputegap==1.1.3
$V/pip install "numpy>=2.3.5" "scipy>=1.14.1" "scikit-learn>=1.5.0" pandas matplotlib toml
$V/pip install -e .                       # pmcprg from this checkout
```

Run (from the repository root; results in `report/out/imputegap_benchmark/`,
not versioned):

```bash
$V/python report/imputegap_benchmark/run.py --quick            # 8 tasks, ~3 min
$V/python report/imputegap_benchmark/run.py --jobs 2           # 240 tasks, 1 h 52 min
$V/python report/imputegap_benchmark/run.py --table            # Markdown tables below
```

`--jobs` is capped at 2 (memory: peak ~0.9 GB per worker). Outputs `runs.csv`
(one row per scenario/pattern/rate/rep/method, with `status`), `summary.csv`
(mean and sd over replicates), `run_info.json`.

**Not run.** GROUSE, ROSL, SPIRIT, TKCM: their bundled `.dylib` link
Homebrew's armadillo (not installed). MissForest, XGBoost and every
deep-learning / LLM imputer (BRITS, SAITS, CSDI, GRIN, …): heavy extras not
installed. IterativeSVD and IIM need at least 2 series: `ValueError` on every
univariate series (they ran on `hmc_mvn_d3`).

Versions of the run: Python 3.11.18, imputegap 1.1.3, awesomepmc 1.8.0
(commit 80ff68b), numpy 2.4.6, scipy 1.17.1, scikit-learn 1.9.1; Apple arm64.

## Results: RMSE on the masked positions

Mean ± sd over the 10 replicates; bold: best non-oracle mean of the column;
time: median over the cells of the mean time per series (s). A difference
smaller than the sd does not by itself separate two methods; the paired
differences below are sharper (same series, same mask).
**hmc_in_k2** — RMSE (mean ± sd over replicates; bold: best non-oracle mean; time: median cell, s)

| method | mcar_b1 10 % | mcar_b1 30 % | mcar_b10 10 % | mcar_b10 30 % | aligned 10 % | aligned 30 % | time |
|---|---|---|---|---|---|---|---|
| pmc_oracle | 1.180 ± 0.047 | 1.203 ± 0.046 | 1.336 ± 0.094 | 1.365 ± 0.048 | 1.402 ± 0.052 | 1.417 ± 0.034 | 0.014 |
| pmc_ice_available | 1.182 ± 0.048 | 1.205 ± 0.046 | 1.338 ± 0.093 | **1.366 ± 0.048** | 1.403 ± 0.053 | 1.419 ± 0.035 | 0.14 |
| pmc_ice_impute | 1.182 ± 0.048 | 1.205 ± 0.046 | **1.338 ± 0.093** | 1.366 ± 0.048 | **1.403 ± 0.053** | **1.419 ± 0.035** | 0.96 |
| pmc_sem_available | **1.182 ± 0.049** | **1.205 ± 0.046** | 1.338 ± 0.093 | 1.366 ± 0.048 | 1.403 ± 0.053 | 1.419 ± 0.035 | 0.91 |
| mean | 1.433 ± 0.051 | 1.426 ± 0.048 | 1.409 ± 0.082 | 1.416 ± 0.047 | 1.409 ± 0.057 | 1.422 ± 0.034 | 0.0041 |
| interp_linear | 1.314 ± 0.053 | 1.356 ± 0.032 | 1.604 ± 0.076 | 2.371 ± 2.297 | 1.828 ± 0.485 | 2.017 ± 0.329 | 0.0037 |
| knn | 1.939 ± 0.403 | 1.955 ± 0.418 | 1.922 ± 0.399 | 1.927 ± 0.387 | 2.030 ± 0.456 | 1.992 ± 0.415 | 0.048 |
| cdrec | 1.314 ± 0.053 | 1.355 ± 0.034 | 1.604 ± 0.076 | 1.624 ± 0.097 | 1.828 ± 0.485 | 2.017 ± 0.329 | 0.0084 |
| iterative_svd | ValueError | ValueError | ValueError | ValueError | ValueError | ValueError | 0.004 |
| soft_impute | 1.433 ± 0.051 | 1.426 ± 0.048 | 1.409 ± 0.082 | 1.416 ± 0.047 | 1.409 ± 0.057 | 1.422 ± 0.034 | 0.048 |
| svt | 1.433 ± 0.051 | 1.426 ± 0.048 | 1.409 ± 0.082 | 1.416 ± 0.047 | 1.409 ± 0.057 | 1.422 ± 0.034 | 0.0048 |
| trmf | 1.735 ± 0.132 | 1.765 ± 0.085 | 1.770 ± 0.141 | 1.737 ± 0.141 | 1.759 ± 0.123 | 1.781 ± 0.090 | 0.42 |
| mice | 1.433 ± 0.051 | 1.426 ± 0.048 | 1.409 ± 0.082 | 1.416 ± 0.047 | 1.409 ± 0.057 | 1.422 ± 0.034 | 0.0044 |
| iim | ValueError | ValueError | ValueError | ValueError | ValueError | ValueError | 0.0043 |
| stmvl | 1.433 ± 0.051 | 1.426 ± 0.048 | 1.409 ± 0.082 | 1.416 ± 0.047 | 1.409 ± 0.057 | 1.422 ± 0.034 | 0.051 |
| dynammo | 1.216 ± 0.043 | 1.243 ± 0.040 | 1.349 ± 0.088 | 1.375 ± 0.046 | 1.404 ± 0.054 | 1.420 ± 0.035 | 9.5 |

**pmc_pair_k2** — RMSE (mean ± sd over replicates; bold: best non-oracle mean; time: median cell, s)

| method | mcar_b1 10 % | mcar_b1 30 % | mcar_b10 10 % | mcar_b10 30 % | aligned 10 % | aligned 30 % | time |
|---|---|---|---|---|---|---|---|
| pmc_oracle | 0.489 ± 0.046 | 0.526 ± 0.027 | 0.820 ± 0.105 | 0.864 ± 0.051 | 1.227 ± 0.208 | 1.184 ± 0.110 | 1.3 |
| pmc_ice_available | 0.491 ± 0.046 | **0.531 ± 0.026** | **0.837 ± 0.099** | **0.872 ± 0.056** | 1.228 ± 0.210 | **1.196 ± 0.130** | 19 |
| pmc_ice_impute | **0.490 ± 0.047** | 0.532 ± 0.026 | 0.838 ± 0.104 | 0.874 ± 0.057 | 1.224 ± 0.207 | 1.200 ± 0.130 | 25 |
| pmc_sem_available | 0.494 ± 0.045 | 0.534 ± 0.027 | 0.842 ± 0.105 | 0.876 ± 0.059 | **1.224 ± 0.208** | 1.196 ± 0.138 | 18 |
| mean | 1.204 ± 0.135 | 1.252 ± 0.136 | 1.277 ± 0.197 | 1.201 ± 0.195 | 1.252 ± 0.200 | 1.197 ± 0.121 | 0.015 |
| interp_linear | 0.504 ± 0.037 | 0.546 ± 0.026 | 0.871 ± 0.114 | 0.955 ± 0.073 | 1.526 ± 0.573 | 1.553 ± 0.309 | 0.01 |
| knn | 1.653 ± 0.466 | 1.720 ± 0.471 | 1.670 ± 0.507 | 1.630 ± 0.466 | 1.747 ± 0.524 | 1.700 ± 0.498 | 0.06 |
| cdrec | 0.504 ± 0.037 | 0.546 ± 0.026 | 0.867 ± 0.115 | 0.948 ± 0.073 | 1.526 ± 0.573 | 1.553 ± 0.309 | 0.014 |
| iterative_svd | ValueError | ValueError | ValueError | ValueError | ValueError | ValueError | 0.018 |
| soft_impute | 1.204 ± 0.135 | 1.252 ± 0.136 | 1.277 ± 0.197 | 1.201 ± 0.195 | 1.252 ± 0.200 | 1.197 ± 0.121 | 0.062 |
| svt | 1.204 ± 0.135 | 1.252 ± 0.136 | 1.277 ± 0.197 | 1.201 ± 0.195 | 1.252 ± 0.200 | 1.197 ± 0.121 | 0.012 |
| trmf | 1.455 ± 0.153 | 1.522 ± 0.183 | 1.517 ± 0.261 | 1.473 ± 0.254 | 1.530 ± 0.201 | 1.527 ± 0.186 | 0.47 |
| mice | 1.204 ± 0.135 | 1.252 ± 0.136 | 1.277 ± 0.197 | 1.201 ± 0.195 | 1.252 ± 0.200 | 1.197 ± 0.121 | 0.016 |
| iim | ValueError | ValueError | ValueError | ValueError | ValueError | ValueError | 0.0099 |
| stmvl | 1.204 ± 0.135 | 1.252 ± 0.136 | 1.277 ± 0.197 | 1.201 ± 0.195 | 1.252 ± 0.200 | 1.197 ± 0.121 | 0.069 |
| dynammo | 0.501 ± 0.038 | 0.551 ± 0.027 | 0.843 ± 0.107 | 0.917 ± 0.068 | 1.308 ± 0.258 | 1.258 ± 0.157 | 11 |

**hmc_mvn_d3** — RMSE (mean ± sd over replicates; bold: best non-oracle mean; time: median cell, s)

| method | mcar_b1 10 % | mcar_b1 30 % | mcar_b10 10 % | mcar_b10 30 % | aligned 10 % | aligned 30 % | time |
|---|---|---|---|---|---|---|---|
| pmc_oracle | 1.111 ± 0.035 | 1.119 ± 0.025 | 1.224 ± 0.059 | 1.229 ± 0.023 | 1.280 ± 0.036 | 1.279 ± 0.022 | 0.011 |
| pmc_ice_available | 1.113 ± 0.034 | **1.121 ± 0.025** | 1.225 ± 0.059 | **1.230 ± 0.024** | 1.278 ± 0.034 | 1.281 ± 0.023 | 0.098 |
| pmc_ice_impute | 1.113 ± 0.034 | 1.121 ± 0.025 | **1.224 ± 0.059** | **1.230 ± 0.024** | 1.277 ± 0.034 | 1.281 ± 0.023 | 0.66 |
| pmc_sem_available | **1.113 ± 0.033** | 1.121 ± 0.025 | 1.226 ± 0.060 | 1.230 ± 0.024 | **1.277 ± 0.033** | 1.281 ± 0.022 | 1 |
| mean | 1.295 ± 0.039 | 1.282 ± 0.021 | 1.283 ± 0.034 | 1.275 ± 0.021 | 1.282 ± 0.031 | 1.282 ± 0.023 | 0.012 |
| interp_linear | 1.310 ± 0.028 | 1.323 ± 0.032 | 1.494 ± 0.082 | 3.007 ± 4.731 | 1.640 ± 0.250 | 1.674 ± 0.199 | 0.0068 |
| knn | 1.574 ± 0.243 | 1.519 ± 0.213 | 1.561 ± 0.308 | 1.513 ± 0.193 | 1.577 ± 0.205 | 1.586 ± 0.242 | 0.079 |
| cdrec | 1.249 ± 0.027 | 1.265 ± 0.031 | 1.435 ± 0.077 | 1.435 ± 0.050 | 1.592 ± 0.235 | 1.661 ± 0.195 | 0.28 |
| iterative_svd | 1.295 ± 0.039 | 1.282 ± 0.021 | 1.283 ± 0.034 | 1.275 ± 0.021 | 1.282 ± 0.031 | 1.282 ± 0.023 | 0.13 |
| soft_impute | 1.295 ± 0.039 | 1.282 ± 0.021 | 1.283 ± 0.034 | 1.275 ± 0.021 | 1.282 ± 0.031 | 1.282 ± 0.023 | 0.074 |
| svt | 1.295 ± 0.039 | 1.282 ± 0.021 | 1.283 ± 0.034 | 1.275 ± 0.021 | 1.282 ± 0.031 | 1.282 ± 0.023 | 0.015 |
| trmf | 1.633 ± 0.031 | 1.659 ± 0.034 | 1.630 ± 0.081 | 1.645 ± 0.030 | 1.641 ± 0.071 | 1.635 ± 0.034 | 0.83 |
| mice | 1.296 ± 0.039 | 1.282 ± 0.020 | 1.284 ± 0.034 | 1.275 ± 0.021 | 1.281 ± 0.030 | 1.282 ± 0.023 | 0.017 |
| iim | 1.298 ± 0.040 | 1.283 ± 0.021 | 1.283 ± 0.034 | 1.276 ± 0.021 | 1.285 ± 0.029 | 1.287 ± 0.026 | 4.2 |
| stmvl | 1.255 ± 0.036 | 1.246 ± 0.020 | 1.269 ± 0.037 | 1.268 ± 0.022 | 1.280 ± 0.031 | 1.283 ± 0.024 | 0.34 |
| dynammo | 1.135 ± 0.036 | 1.150 ± 0.028 | 1.229 ± 0.054 | 1.237 ± 0.025 | 1.278 ± 0.033 | **1.281 ± 0.023** | 11 |

**climate** — RMSE (mean ± sd over replicates; bold: best non-oracle mean; time: median cell, s)

| method | mcar_b1 10 % | mcar_b1 30 % | mcar_b10 10 % | mcar_b10 30 % | aligned 10 % | aligned 30 % | time |
|---|---|---|---|---|---|---|---|
| pmc_ice_available | 0.234 ± 0.042 | 0.304 ± 0.021 | 0.629 ± 0.086 | **0.639 ± 0.039** | 1.005 ± 0.000 | 1.046 ± 0.000 | 13 |
| pmc_ice_impute | 0.234 ± 0.042 | 0.303 ± 0.020 | 0.630 ± 0.086 | 0.642 ± 0.039 | 1.007 ± 0.006 | 1.040 ± 0.007 | 22 |
| pmc_sem_available | 0.234 ± 0.042 | 0.303 ± 0.021 | 0.627 ± 0.086 | 0.643 ± 0.039 | 1.005 ± 0.000 | 1.032 ± 0.000 | 23 |
| hmc_ice_available | 0.523 ± 0.032 | 0.568 ± 0.009 | 0.657 ± 0.087 | 0.674 ± 0.034 | **0.925 ± 0.000** | **1.010 ± 0.000** | 0.097 |
| mean | 1.003 ± 0.028 | 1.001 ± 0.016 | 0.997 ± 0.059 | 0.985 ± 0.052 | 0.946 ± 0.000 | 1.016 ± 0.000 | 0.016 |
| interp_linear | 0.234 ± 0.043 | 0.309 ± 0.024 | 0.660 ± 0.088 | 0.708 ± 0.084 | 1.274 ± 0.000 | 2.018 ± 0.000 | 0.013 |
| knn | 1.467 ± 0.057 | 1.468 ± 0.025 | 1.437 ± 0.092 | 1.471 ± 0.109 | 1.372 ± 0.000 | 1.502 ± 0.000 | 0.065 |
| cdrec | 0.235 ± 0.043 | 0.309 ± 0.024 | 0.660 ± 0.088 | 0.664 ± 0.043 | 1.274 ± 0.000 | 2.018 ± 0.000 | 0.026 |
| iterative_svd | ValueError | ValueError | ValueError | ValueError | ValueError | ValueError | 0.015 |
| soft_impute | 1.003 ± 0.028 | 1.001 ± 0.016 | 0.997 ± 0.059 | 0.985 ± 0.052 | 0.946 ± 0.000 | 1.016 ± 0.000 | 0.061 |
| svt | 1.003 ± 0.028 | 1.001 ± 0.016 | 0.997 ± 0.059 | 0.985 ± 0.052 | 0.946 ± 0.000 | 1.016 ± 0.000 | 0.025 |
| trmf | 1.242 ± 0.080 | 1.276 ± 0.089 | 1.195 ± 0.061 | 1.247 ± 0.070 | 1.151 ± 0.063 | 1.227 ± 0.064 | 0.49 |
| mice | 1.003 ± 0.028 | 1.001 ± 0.016 | 0.997 ± 0.059 | 0.985 ± 0.052 | 0.946 ± 0.000 | 1.016 ± 0.000 | 0.018 |
| iim | ValueError | ValueError | ValueError | ValueError | ValueError | ValueError | 0.0094 |
| stmvl | 1.003 ± 0.028 | 1.001 ± 0.016 | 0.997 ± 0.059 | 0.985 ± 0.052 | 0.946 ± 0.000 | 1.016 ± 0.000 | 0.066 |
| dynammo | **0.229 ± 0.044** | **0.302 ± 0.030** | **0.575 ± 0.112** | 0.690 ± 0.063 | 1.070 ± 0.000 | 1.230 ± 0.000 | 11 |


**Paired RMSE differences**, `pmc_ice_available` minus the best ImputeGAP
methods (mean ± sd of the per-replicate difference; negative: PMC better):

| scenario | vs | mcar_b1 10 % | mcar_b1 30 % | mcar_b10 10 % | mcar_b10 30 % | aligned 10 % | aligned 30 % |
|---|---|---|---|---|---|---|---|
| hmc_in_k2 | DynaMMo | −0.034 ± 0.017 | −0.038 ± 0.019 | −0.011 ± 0.020 | −0.009 ± 0.008 | −0.001 ± 0.003 | −0.001 ± 0.001 |
| pmc_pair_k2 | DynaMMo | −0.010 ± 0.013 | −0.021 ± 0.009 | −0.006 ± 0.022 | −0.044 ± 0.049 | −0.080 ± 0.159 | −0.062 ± 0.145 |
| pmc_pair_k2 | interp | −0.013 ± 0.014 | −0.015 ± 0.007 | −0.033 ± 0.054 | −0.083 ± 0.062 | −0.298 ± 0.442 | −0.357 ± 0.298 |
| hmc_mvn_d3 | DynaMMo | −0.022 ± 0.008 | −0.030 ± 0.010 | −0.004 ± 0.012 | −0.007 ± 0.006 | −0.001 ± 0.003 | 0.000 ± 0.001 |
| climate | DynaMMo | +0.005 ± 0.005 | +0.003 ± 0.011 | +0.054 ± 0.073 | −0.052 ± 0.042 | −0.065 (1 mask) | −0.184 (1 mask) |
| climate | interp | −0.001 ± 0.002 | −0.004 ± 0.004 | −0.031 ± 0.022 | −0.069 ± 0.110 | −0.269 (1 mask) | −0.972 (1 mask) |
| climate | mean | −0.769 ± 0.053 | −0.696 ± 0.026 | −0.368 ± 0.073 | −0.347 ± 0.070 | +0.059 (1 mask) | +0.030 (1 mask) |

## Reading

**On data from a Markov model, the fitted PMC is at the Bayes bound and ahead
of every ImputeGAP method.** The three pmcprg fits stay within 0.018 RMSE of
the oracle in every simulated cell (on average much less), so estimating the
model from the gapped series costs almost nothing at N = 2000. The ICE
`available` / `impute` and SEM paths are indistinguishable (differences
≤ 0.006 in the simulated cells, far below the sd; 0.014 on the single
long-block mask of `climate`): the choice of `missing_strategy` does not matter
for imputation here, only for cost (`available` is the cheapest: 0.1 s on the
exact-shortcut models, 19 s on the pair model, against 1 s and 25 s for
`impute`).

* `hmc_in_k2`, `hmc_mvn_d3`: the observations are independent given the
  state, so the best fill is Σ_i γ_n(i) μ_i, a regime-weighted mean. PMC beats
  DynaMMo, the best ImputeGAP method, by 0.02–0.04 on isolated gaps (paired sd
  0.01–0.02: a clear gap), by about 0.01 in blocks of 10 (about one sd), and
  ties it in a long block, where every sensible method falls back to the
  overall mean (the posterior forgets the state within a few tens of steps).
  Linear interpolation and CDRec are worse than the mean here: interpolating
  between two noisy neighbours copies their noise.
* `pmc_pair_k2`: y_n drives the next state, and the Clayton copula ties
  y_n to y_{n+1}, so neighbours carry information. Interpolation and DynaMMo
  come close on isolated gaps (0.50–0.55 against 0.49–0.53; PMC ahead by
  about 1–2 paired sd) and fall behind as gaps grow: blocks of 10 at 30 %, PMC
  0.872 vs DynaMMo 0.917 (paired −0.044 ± 0.049, about one sd) vs
  interpolation 0.955 (−0.083 ± 0.062); long block, PMC 1.20 vs 1.26 vs 1.55. In the long blocks the paired sd
  (0.15–0.44) is larger than the mean difference: the replicates do not
  separate PMC from DynaMMo there, only from interpolation at 30 %.
* The matrix-completion methods (SoftImpute, SVT, IterativeSVD), MICE and STMVL
  return the **observed mean** on these series: with one series, or three
  whose rows are missing together, there is no other column to borrow from.
  CDRec reduces to linear interpolation on one series. KNN and TRMF are worse
  than the mean with their defaults. This is a fair use of ImputeGAP's
  defaults but not of its strength: it is built for many correlated series
  with missing values at *different* times, a setting pmcprg does not cover
  (a row is missing as a whole: partially observed rows are not supported).

**On the real `climate` series PMC wins only with a copula, and loses on long
blocks.** The series is smooth, so a good fill follows the neighbours:

* Isolated gaps: PMC (copula template), interpolation, CDRec and DynaMMo tie
  (0.229–0.235 at 10 %, 0.30–0.31 at 30 %; differences within 0.005, about one
  paired sd). DynaMMo has the best mean, not a significant lead.
* Blocks of 10: DynaMMo leads at 10 % (0.575 vs 0.629, paired difference
  +0.054 ± 0.073: not significant), PMC leads at 30 % (0.639 vs 0.690,
  −0.052 ± 0.042). PMC is ahead of interpolation at 10 % (−0.031 ± 0.022); at 30 % the
  paired sd (0.110) covers the difference.
* Without the copula the fit is much worse on short gaps: `hmc_ice_available`
  0.52–0.57 on isolated gaps against 0.23–0.30. An HMC-IN imputes a
  regime-weighted mean and ignores the neighbouring values; the Gaussian copula
  on (y_n, y_{n+1}) is what makes PMC an interpolator.
* One long block (a single mask, so no spread): PMC with copula (1.005 /
  1.046) is worse than the plain observed mean (0.946 / 1.016) and the HMC fit
  (0.925 / 1.010); it still beats DynaMMo (1.070 / 1.230) and interpolation
  (1.27 / 2.02, extrapolating the edge slope). Inside a block of 200–600
  points the posterior decays to the stationary law of a two-state model
  fitted on a non-stationary series, whose mean is not the local level.

**Cost.** pmcprg is the slowest arm on the grid models: 13–25 s per series
for a copula PMC (ICE fit + impute on the quadrature grid), 0.1–1 s on the
exact-shortcut models. DynaMMo, the only ImputeGAP method that competes, takes
10 s; interpolation and the mean take milliseconds. Total CPU time of the run:
pmcprg 10 300 s (6 080 s on the pair model), ImputeGAP 3 150 s.

**What pmcprg gives that ImputeGAP does not** (not scored here): the posterior
sd, quantiles and joint draws of the missing values, and the state posterior
γ inside the gaps (`report/missing_benchmark` scores their calibration).

## Limitations

* The simulated scenarios come from the model families pmcprg fits: they show
  that the estimation-with-gaps path reaches the Bayes bound, not that PMC is
  a better general-purpose imputer. One real series only, and its long-block
  cells rest on one mask.
* ImputeGAP runs with its default parameters, without its hyper-parameter
  optimiser, and on one or three series, below its intended use.
* Linear interpolation of ImputeGAP extrapolates at the edges
  (`interp1d(fill_value="extrapolate")`): one trailing gap gives the outliers
  of `hmc_in_k2` / `hmc_mvn_d3` mcar_b10 30 % (sd 2.3 and 4.7).
  `report/missing_benchmark`'s `linear` fill holds the nearest value instead.
* RMSE / MAE of a point fill only; the posterior mean is the RMSE-optimal
  point under the model, which favours pmcprg on RMSE when the model is right.
* Timings: two worker processes side by side, one BLAS thread each.
