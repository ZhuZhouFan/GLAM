"""Shared utilities for HAR-RV model estimation and forecasting."""

import os
import numpy as np
import pandas as pd

_FILE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_DIR = os.path.join(_FILE_DIR, 'data')
DEFAULT_OUTPUT_DIR = os.path.join(_FILE_DIR, 'results')


def load_rv_data(dataset, data_dir=None):
    """Load pre-computed daily RV data for a given dataset.

    Parameters
    ----------
    dataset : str
        'SPY' or 'CSI300'.
    data_dir : str, optional
        Directory containing CSV files. Defaults to ``RV/data/``.

    Returns
    -------
    pd.DataFrame
        DataFrame indexed by DATE with columns RV, SQRT_RV, LOG_RV, etc.
    """
    if data_dir is None:
        data_dir = DEFAULT_DATA_DIR
    path = os.path.join(data_dir, f'{dataset}_RV_iqr10_regular_hours.csv')
    df = pd.read_csv(path)
    df['DATE'] = pd.to_datetime(df['DATE'])
    df = df.set_index('DATE').sort_index()
    return df


def ensure_output_dir(output_dir=None):
    """Return output directory path, creating it if needed."""
    if output_dir is None:
        output_dir = DEFAULT_OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def calculate_har_components(df, rv_col='RV'):
    """Add daily / weekly / monthly HAR lag components to *df*.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain column *rv_col*.
    rv_col : str
        Column to use (e.g. 'SQRT_RV', 'LOG_RV').

    Returns
    -------
    pd.DataFrame
        Copy of *df* with columns RV_daily, RV_weekly, RV_monthly added.
    """
    df = df.copy()
    df['RV_daily'] = df[rv_col]
    df['RV_weekly'] = df[rv_col].rolling(window=5).mean()
    df['RV_monthly'] = df[rv_col].rolling(window=22).mean()
    return df


def evaluate_forecasts(forecasts, actuals):
    """Compute forecast evaluation metrics.

    Returns
    -------
    dict
        Keys: MAE, MSE, RMSE, MAPE, R2, Corr, N.
    """
    forecasts = np.asarray(forecasts, dtype=float)
    actuals = np.asarray(actuals, dtype=float)

    mask = np.isfinite(forecasts) & np.isfinite(actuals)
    forecasts = forecasts[mask]
    actuals = actuals[mask]

    errors = actuals - forecasts
    squared_errors = errors ** 2
    abs_errors = np.abs(errors)
    pct_errors = 100 * errors / actuals

    return {
        'MAE': np.mean(abs_errors),
        'MSE': np.mean(squared_errors),
        'RMSE': np.sqrt(np.mean(squared_errors)),
        'MAPE': np.mean(np.abs(pct_errors)),
        'R2': 1 - np.sum(squared_errors) / np.sum((actuals - np.mean(actuals)) ** 2),
        'Corr': np.corrcoef(forecasts, actuals)[0, 1] if len(forecasts) > 1 else np.nan,
        'N': len(forecasts),
    }


def print_forecast_evaluation(results, horizons):
    """Print a table of out-of-sample forecast metrics.

    Parameters
    ----------
    results : dict
        ``{horizon: {'forecasts': [...], 'actuals': [...], ...}}``.
    horizons : list of int

    Returns
    -------
    dict
        ``{horizon: metrics_dict}``.
    """
    horizon_names = {1: '1-Day', 5: '1-Week', 10: '2-Weeks'}

    print(f"\n{'='*80}")
    print("Out-of-Sample Forecast Evaluation")
    print(f"{'='*80}")
    print(f"\n{'Horizon':<15} {'N':>8} {'MAE':>12} {'RMSE':>12} "
          f"{'MAPE':>10} {'R2':>10} {'Corr':>10}")
    print(f"{'-'*80}")

    all_metrics = {}
    for h in horizons:
        metrics = evaluate_forecasts(
            results[h]['forecasts'], results[h]['actuals'])
        all_metrics[h] = metrics
        name = horizon_names.get(h, f'{h}-Day')
        print(f"{name:<15} {metrics['N']:>8} "
              f"{metrics['MAE']:>12.6f} {metrics['RMSE']:>12.6f} "
              f"{metrics['MAPE']:>10.4f}% {metrics['R2']:>10.6f} "
              f"{metrics['Corr']:>10.6f}")

    print(f"{'='*80}\n")
    return all_metrics


def print_multivariate_forecast_evaluation(forecast_results, horizons,
                                           dim_names=('SPY', 'CSI300')):
    """Print forecast metrics for multivariate models."""
    print("\n" + "=" * 90)
    print("OUT-OF-SAMPLE FORECAST EVALUATION")
    print("=" * 90)

    for h in horizons:
        print(f"\nHorizon: {h} day(s)")
        print("-" * 90)

        for dim_name in dim_names:
            key_f = f'forecasts_{dim_name[:3].upper()}'
            key_a = f'actuals_{dim_name[:3].upper()}'

            forecasts = np.array(forecast_results[h][key_f])
            actuals = np.array(forecast_results[h][key_a])

            valid = np.isfinite(forecasts) & np.isfinite(actuals)
            forecasts = forecasts[valid]
            actuals = actuals[valid]

            if len(forecasts) < 10:
                print(f"{dim_name}: Insufficient valid forecasts")
                continue

            errors = forecasts - actuals
            rmse = np.sqrt(np.mean(errors ** 2))
            mae = np.mean(np.abs(errors))
            mape = np.mean(np.abs(errors / (actuals + 1e-10))) * 100
            ss_res = np.sum(errors ** 2)
            ss_tot = np.sum((actuals - np.mean(actuals)) ** 2)
            r2 = 1 - (ss_res / ss_tot) if ss_tot > 1e-10 else np.nan

            print(f"{dim_name}:")
            print(f"  N forecasts: {len(forecasts)}")
            print(f"  RMSE:        {rmse:.6f}")
            print(f"  MAE:         {mae:.6f}")
            print(f"  MAPE:        {mape:.2f}%")
            print(f"  R-squared:   {r2:.6f}")

    print("=" * 90)


def identify_significant_predictors(p_values, all_predictors, threshold=0.10):
    """Return the subset of *all_predictors* whose p-values are below *threshold*.

    Parameters
    ----------
    p_values : array-like
        P-values for [intercept, predictor_1, ..., predictor_k].
        The intercept (index 0) is always skipped.
    all_predictors : list of str
        Names corresponding to indices 1..k.
    threshold : float

    Returns
    -------
    list of str
        Significant predictor names. Falls back to *all_predictors* if none.
    """
    significant = []
    for i, pred in enumerate(all_predictors):
        if i + 1 < len(p_values) and p_values[i + 1] < threshold:
            significant.append(pred)

    if not significant:
        print(f"Warning: No predictors significant at p < {threshold}, "
              f"using all predictors.")
        return list(all_predictors)
    return significant


def identify_significant_predictors_multivariate(p_values_list,
                                                  all_predictors,
                                                  threshold=0.10):
    """Union of significant predictors across multiple dimensions.

    Parameters
    ----------
    p_values_list : list of array-like
        One p-value array per dimension.
    all_predictors : list of str
    threshold : float

    Returns
    -------
    list of str
    """
    sig_set = set()
    for p_values in p_values_list:
        for i, pred in enumerate(all_predictors):
            if i + 1 < len(p_values) and p_values[i + 1] < threshold:
                sig_set.add(pred)

    significant = sorted(sig_set)
    if not significant:
        print(f"Warning: No predictors significant at p < {threshold}, "
              f"using all predictors.")
        return list(all_predictors)
    return significant
