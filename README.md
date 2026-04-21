# GLAM: Generalized Laguerre Gamma Distribution

Implementation of "A new family of generalized Laguerred gamma distributions: With applications in finance.". GLAM is a flexible parametric distribution family built on generalized Laguerre polynomials that can accommodate a wide range of skewness and kurtosis combinations while retaining closed-form density, moments, and hazard function.

This repository contains two self-contained applications that exercise GLAM in different settings:

| Application | Location | Language | Target |
|-------------|----------|----------|--------|
| **GLAM-ACD** — Autoregressive Conditional Duration models for intraday financial transactions | [`ACD/`](ACD/) | MATLAB | Trade / volume durations |
| **GLAM-HAR** — HAR-type models with GLAM innovations for realized volatility forecasting | [`RV/`](RV/) | Python | Daily realized volatility |

The two applications share the same distributional core (GLAM) but are implemented independently so that each can be reproduced without the other.

In particular, the GLAM-ACD application was developed by [Ningning Zhang](https://ningningzhang-nina.github.io/), whose contribution to this repository is greatly appreciated. We also sincerely thank her for making the related code publicly available in her [GitHub repository](https://github.com/ningningzhang-nina/Glam-ACD), which provides further details on the GLAM-ACD implementation.

---

## 1. Application 1 — GLAM-ACD (Duration Modeling)

[`ACD/`](ACD/) contains MATLAB code for modeling transaction / volume durations using the Autoregressive Conditional Duration (ACD) framework with GLAM innovations, benchmarked against standard parametric alternatives (exponential, Weibull, Burr, generalized gamma, and their log-ACD counterparts).

### Contents

```
ACD/
├── basic/         Skewness-kurtosis frontier, modes, and hazard plots for GLAM
├── Simulation/    Monte Carlo study of finite-sample MLE for GLAM-ACD
└── Application/   Empirical application to volume durations of six stocks
```

### Basic properties (`ACD/basic/`)

Reproduces the GLAM-distribution diagnostic plots:

1. Skewness–kurtosis admissible region: `compute_skew_kurt_frontier.m` → `plot_skew_kurt.m`
2. Modes across parameter configurations: `plot_modes.m`
3. Hazard function shapes: `plot_hazard.m`

### Simulation study (`ACD/Simulation/`)

Two parameter configurations (`data1`, `data2`) and two sample sizes (`n = 500`, `n = 1000`) are used to assess the finite-sample performance of MLE for `GLAM_1`-ACD and `GLAM_2`-ACD, as well as the log-ACD variants.

Typical workflow:

```matlab
% 1. Generate GLAM-distributed innovations and simulate GLAM-ACD paths
generate_glad1_data1_n1000_r2000

% 2. Fit GLAM-ACD on each replication
simulation_glad1_acd_data1_n1000_r500

% 3. Aggregate and summarise results
simulation_results_output
```

Replace the filename stem with the desired configuration (`glad1`/`glad2`, `data1`/`data2`, `n500`/`n1000`, `logacd1`/`logacd2`).

### Empirical application (`ACD/Application/`)

Applies GLAM-ACD and the benchmark models to volume-duration series of six stocks. The pipeline is organised as a sequence of numbered `step*` scripts:

| Script | Purpose |
|--------|---------|
| `step1_pre_volume_deletesome.m` | Build volume-duration series from raw TAQ ticks |
| `step2_description.m` | Descriptive statistics |
| `step2_volume_all_acds.m` | Estimate all ACD specifications on each stock |
| `step3_results.m` | Compute AIC / BIC tables |
| `step4_plot_all_figures.m` | Generate paper figures |

Raw TAQ ticks are not distributed with this repository; see the [Data availability](#data-availability) section below.

---

## 2. Application 2 — GLAM-HAR (Realized Volatility)

[`RV/`](RV/) contains Python code for forecasting daily realized volatility (RV) of SPY and CSI 300 with multivariate HAR-type models whose innovations follow the multivariate GLAM distribution.

### Contents

```
RV/
├── data/                    Pre-computed daily RV series (SPY, CSI 300)
├── preprocessing/           Reference scripts: raw intraday ticks -> daily RV
├── glam_distribution.py     Univariate GLAM_p distribution
├── multivariate_glam.py     Multivariate GLAM_p distribution
├── utils.py                 Data loading, HAR components, forecast metrics
├── diagnostic_tests.py      Ljung-Box Q(M), Q^2(M), Pearson GOF
├── har_glam.py              Univariate HAR-GLAM model (in-sample + rolling OOS)
└── mhar_glam.py             Multivariate HAR-GLAM model (in-sample + rolling OOS)
```

### Data

Pre-computed daily realized volatility series are included in `RV/data/`:

| File | Description |
|------|-------------|
| `SPY_RV_iqr10_regular_hours.csv` | S&P 500 ETF, regular trading hours |
| `CSI300_RV_iqr10_regular_hours.csv` | CSI 300 Index, regular trading hours |

Each CSV has columns `DATE, RV, Outlier_Percentage, SQRT_RV, LOG_RV`, where `RV` denotes daily realized variance and `SQRT_RV`, `LOG_RV` are the square-root and log transforms used as HAR features. The preprocessing scripts that build these series from raw intraday data are in `RV/preprocessing/` for reference only; the raw tick / minute data are not distributed with this repository.

### Quick start

Run everything from the `RV/` directory:

```bash
cd RV

# In-sample estimation of multivariate HAR-GLAM on SPY + CSI 300
python mhar_glam.py --n-nu 1 --beta-bound 5.0 --save-results

# Add rolling-window out-of-sample forecasting (parallel, 1000-day window)
python mhar_glam.py --n-nu 1 --run-forecasting --n-jobs -1 --save-results
```

Key CLI arguments:

| Argument | Default | Meaning |
|----------|---------|---------|
| `--n-nu` | `1` | Number of GLAM shape (ν) parameters per dimension (model order `p`) |
| `--beta-bound` | `10.0` | Symmetric bound on HAR regression coefficients |
| `--window-size` | `1000` | Rolling-window length (trading days) for OOS forecasts |
| `--run-forecasting` | off | Enable rolling-window OOS forecasting after in-sample fit |
| `--save-results` | off | Write parameters, fitted values, and forecasts to disk |
| `--n-jobs` | `50` | Parallel workers for rolling forecasts (`-1` for all cores) |
| `--data-dir` | `RV/data` | Override input data directory |
| `--output-dir` | `RV/results` | Override output directory |

Results (parameter estimates, fitted values, rolling forecasts and metrics) are written to `RV/results/` by default.

All forecast-evaluation quantities (R², adjusted R², MAE, RMSE, MAPE) are reported on the realized volatility scale, not on the transformed (log or sqrt) scale used as HAR features.

---

## Repository structure

```
Glam/
├── README.md
├── .gitignore
├── ACD/               Application 1: MATLAB code for GLAM-ACD
│   ├── README.md
│   ├── basic/
│   ├── Simulation/
│   └── Application/
└── RV/                Application 2: Python code for GLAM-HAR
    ├── data/
    ├── preprocessing/
    ├── glam_distribution.py
    ├── multivariate_glam.py
    ├── utils.py
    ├── diagnostic_tests.py
    ├── har_glam.py
    └── mhar_glam.py
```

---

## Data availability

Due to database restrictions, the original data cannot be redistributed.

- **ACD application**: The volume-duration series are constructed from NYSE TAQ tick data, which is proprietary. Users with TAQ access can regenerate the durations using `ACD/Application/step1_pre_volume_deletesome.m` after updating the paths at the top of that file.
- **RV application**: The intraday data used to compute realized variance are also obtained from the TAQ database. Users can then run the preprocessing scripts in RV/preprocessing to generate the daily RV series.

---

<!-- ## Citation

If you use this code in your research, please cite the accompanying paper (citation to be added upon publication). -->

<!--
```bibtex
@article{glam2025,
  title={Generalized Laguerre Gamma Distribution},
  author={},
  journal={},
  year={}
}
```
-->

## License

This project is released for academic and research purposes.
