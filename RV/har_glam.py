"""HAR-GLAM model: HAR with GLAM_p innovations (see paper Section 5)."""

import pandas as pd
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import inv
from glam_distribution import GLAM
from tqdm import tqdm
from utils import calculate_har_components, print_forecast_evaluation, load_rv_data, ensure_output_dir, identify_significant_predictors
import argparse
import os
from joblib import Parallel, delayed

def har_glam_loglikelihood(params, X, y):
    """Negative log-likelihood for HAR-GLAM model."""
    n, p = X.shape
    
    # Extract parameters
    beta = params[:p]  # Regression coefficients
    nu = params[p:]     # GLAM nu parameters
    
    # Check parameter validity
    nu_array = np.array(nu)
    if len(nu_array) == 0:
        return 1e10
    
    try:
        # Compute log(k_i) = X_i @ beta
        log_k = X @ beta
        k_i = np.exp(log_k)

        # Check for valid k values
        if np.any(k_i <= 0) or np.any(~np.isfinite(k_i)):
            return 1e10
        
        # Compute log-likelihood for each observation
        loglik_total = 0.0
        
        for i in range(n):
            # Create GLAM distribution for this observation
            glam_i = GLAM(alpha=0, s=1, k=k_i[i], nu=nu_array)
            
            # Compute log PDF
            log_pdf_i = np.log(glam_i.pdf(y[i]) + 1e-10)
            
            if not np.isfinite(log_pdf_i):
                return 1e10
            
            loglik_total += log_pdf_i
        
        return -loglik_total  # Return negative for minimization
        
    except Exception as e:
        return 1e10


def estimate_har_glam(X, 
                      y,
                      initial_params=None,
                      method='L-BFGS-B',
                      compute_se=True,
                      beta_bound=5.0,
                      n_nu=1):
    """
    Estimate HAR-GLAM model parameters via maximum likelihood.
    
    Model: y_i ~ GLAM(0, 1, k_i, nu) where log(k_i) = X_i @ beta
    
    Args:
        X: Design matrix (n x p), includes intercept, features in log-RV scale
        y: Target variable (n,), RV values
        initial_params: Initial parameter values [beta, nu]
        method: Optimization method
        compute_se: Whether to compute standard errors
        beta_bound: Bounds for beta parameters
        n_nu: Number of nu parameters
    
    Returns:
        Dictionary with estimation results
    """
    n, n_beta = X.shape
    
    # Default initial values
    if initial_params is None:
        # Initialize beta parameters to 0 and nu parameters to -0.8
        # initial_params = [0] + [10.0] * (n_beta - 1) + [0.0] * n_nu 
        initial_params = [0.0] * (n_nu + n_beta)
            
    n_params = len(initial_params)
    
    # Bounds
    bounds = []
    # Beta parameters: controlled by hyperparameter
    for i in range(n_beta):
        # if i == 0:
        #     bounds.append((-beta_bound, beta_bound))
        # else:
        #     bounds.append((0, beta_bound))
        bounds.append((-beta_bound, beta_bound))
        # bounds.append((0, beta_bound))
    # Nu parameters: GLAM distribution constraints
    for i in range(n_nu):
        bounds.append((-5, 5))
    
    # Optimize
    result = minimize(
        har_glam_loglikelihood,
        x0=initial_params,
        args=(X, y),
        method=method,
        bounds=bounds,
        options={'maxiter': 1000}
    )
    
    output = {
        'params': result.x,
        'beta': result.x[:n_beta],
        'nu': result.x[n_beta:],
        'loglik': -result.fun,
        'success': result.success,
        'message': result.message,
        'n_obs': n,
        'n_params': n_params
    }
    
    # Compute asymptotic standard errors
    if compute_se and result.success:
        se = compute_har_glam_se(result.x, X, y)
        output['se'] = se
        output['se_beta'] = se[:n_beta]
        output['se_nu'] = se[n_beta:]
        
        # Compute p-values for beta coefficients
        from scipy.stats import norm
        output['p_values_beta'] = np.zeros(n_beta)
        for i in range(n_beta):
            t_stat = output['beta'][i] / output['se_beta'][i] if output['se_beta'][i] > 0 else np.nan
            output['p_values_beta'][i] = 2 * (1 - norm.cdf(np.abs(t_stat))) if np.isfinite(t_stat) else np.nan
    else:
        output['se'] = np.full(n_params, np.nan)
        output['se_beta'] = np.full(n_beta, np.nan)
        output['se_nu'] = np.full(n_nu, np.nan)
        output['p_values_beta'] = np.full(n_beta, np.nan)
    
    # Compute information criteria
    output['aic'] = 2 * n_params - 2 * output['loglik']
    output['bic'] = np.log(n) * n_params - 2 * output['loglik']
    
    # Compute R-squared and adjusted R-squared
    if result.success:
        # Compute fitted values: E[y_i] where y_i ~ GLAM(0, 1, k_i, nu)
        # The mean of GLAM(0, 1, k, nu) is k * mean_k1 where mean_k1 is computed from nu
        # In the model: log(k_i) = X_i @ beta
        
        # First, compute mean_k1 for the estimated nu parameters
        temp_glam = GLAM(alpha=0, s=1, k=1.0, nu=output['nu'])
        mean_k1 = temp_glam.mean()
        
        # Compute k_i and then the expected values
        log_k = X @ output['beta']
        k_fitted = np.exp(log_k)
        
        fitted_values = k_fitted * mean_k1  # Note that there is a linear relationship between k_i and its mean
        
        # Compute residuals
        residuals = y - fitted_values
        
        # Remove any NaN or infinite values
        valid_mask = np.isfinite(fitted_values) & np.isfinite(y) & (np.abs(fitted_values) < 3)
        
        if np.sum(valid_mask) < 10:  # Need at least 10 valid observations
            output['r_squared'] = np.nan
            output['adj_r_squared'] = np.nan
        else:
            # Compute R-squared only for valid observations
            y_valid = y[valid_mask]
            fitted_valid = fitted_values[valid_mask]
            
            # R-squared: 1 - SSR/SST
            ss_res = np.sum((y_valid - fitted_valid)**2)
            ss_tot = np.sum((y_valid - np.mean(y_valid))**2)
            
            if ss_tot > 1e-10:  # Avoid division by zero
                output['r_squared'] = 1 - (ss_res / ss_tot)
            else:
                output['r_squared'] = np.nan
            
            # Adjusted R-squared: 1 - (1-R²)*(n-1)/(n-p-1)
            n_valid = np.sum(valid_mask)
            if n_valid > n_params + 1 and np.isfinite(output['r_squared']):
                output['adj_r_squared'] = 1 - (1 - output['r_squared']) * (n_valid - 1) / (n_valid - n_params - 1)
            else:
                output['adj_r_squared'] = np.nan
        
        output['fitted_values'] = fitted_values
        output['residuals'] = residuals
        output['mean_k1'] = mean_k1  # Store for reference
    else:
        output['r_squared'] = np.nan
        output['adj_r_squared'] = np.nan
        output['fitted_values'] = np.full(n, np.nan)
        output['residuals'] = np.full(n, np.nan)
    
    return output


def compute_har_glam_se(params, X, y, maxlags=5, use_proportional=True):
    """
    Compute Newey-West HAC robust standard errors for HAR-GLAM model.
    
    Uses sandwich estimator: Var(θ) = H^(-1) * S * H^(-1)
    where H is the Hessian and S is the Newey-West HAC covariance matrix.
    """
    n, n_beta = X.shape
    n_params = len(params)
    params = np.array(params)
    
    # Compute step sizes for numerical derivatives
    if use_proportional:
        epsilon = 0.00001 * np.abs(params)
        epsilon = np.maximum(epsilon, 1e-8)
    else:
        epsilon = np.full(n_params, 1e-5)
    
    # Compute numerical gradient for each observation
    gradients = np.zeros((n, n_params))
    
    for i in range(n):
        X_i = X[i:i+1]
        y_i = y[i:i+1]
        
        for j in range(n_params):
            params_plus = params.copy()
            params_minus = params.copy()
            params_plus[j] += epsilon[j]
            params_minus[j] -= epsilon[j]
            
            loglik_plus = -har_glam_loglikelihood(params_plus, X_i, y_i)
            loglik_minus = -har_glam_loglikelihood(params_minus, X_i, y_i)
            
            gradients[i, j] = (loglik_plus - loglik_minus) / (2 * epsilon[j])
    
    # Compute Newey-West HAC covariance matrix S
    # S = S_0 + Σ_{l=1}^L w_l * (S_l + S_l')
    S = np.zeros((n_params, n_params))
    
    # S_0: sum of outer products of gradients
    for i in range(n):
        S += np.outer(gradients[i], gradients[i])
    
    # Add autocovariances with Bartlett kernel weights
    for lag in range(1, min(maxlags + 1, n)):
        weight = 1.0 - lag / (maxlags + 1)
        S_lag = np.zeros((n_params, n_params))
        
        for i in range(lag, n):
            S_lag += np.outer(gradients[i], gradients[i - lag])
        
        S += weight * (S_lag + S_lag.T)
    
    # Compute numerical Hessian
    def neg_loglik(p):
        return har_glam_loglikelihood(p, X, y)
    
    hessian = np.zeros((n_params, n_params))
    
    for i in range(n_params):
        for j in range(n_params):
            x1 = params.copy()
            x2 = params.copy()
            x3 = params.copy()
            x4 = params.copy()
            
            x1[i] += epsilon[i]; x1[j] += epsilon[j]
            x2[i] += epsilon[i]; x2[j] -= epsilon[j]
            x3[i] -= epsilon[i]; x3[j] += epsilon[j]
            x4[i] -= epsilon[i]; x4[j] -= epsilon[j]
            
            LLF1 = neg_loglik(x1)
            LLF2 = neg_loglik(x2)
            LLF3 = neg_loglik(x3)
            LLF4 = neg_loglik(x4)
            
            hessian[i, j] = (LLF1 - LLF2 - LLF3 + LLF4) / (4 * epsilon[i] * epsilon[j])
    
    try:
        # Compute sandwich estimator: H^(-1) * S * H^(-1)
        H_inv = inv(hessian)
        cov_matrix = H_inv @ S @ H_inv
        se = np.sqrt(np.abs(np.diag(cov_matrix)))
        
        if np.any(np.isnan(se)) or np.any(np.isinf(se)):
            return np.full(n_params, np.nan)
        
        return se
    except:
        return np.full(n_params, np.nan)


def print_estimation_results(results, model_name="HAR-GLAM"):
    """Print formatted estimation results."""
    print(f"\n{'='*70}")
    print(f"{model_name} Model Estimation Results")
    print(f"{'='*70}")
    print(f"Number of observations: {results['n_obs']}")
    print(f"R-squared: {results['r_squared']:.6f}")
    print(f"Adjusted R-squared: {results['adj_r_squared']:.6f}")
    print(f"Log-likelihood: {results['loglik']:.4f}")
    print(f"AIC: {results['aic']:.4f}")
    print(f"BIC: {results['bic']:.4f}")
    print(f"\n{'-'*70}")
    print("Regression Coefficients (β):")
    print(f"{'-'*70}")
    print(f"{'Variable':<15} {'Coefficient':>12} {'Std Error':>12} {'t-stat':>10} {'p-value':>10} {'Sig':<5}")
    print(f"{'-'*70}")
    
    var_names = ['Intercept', 'RV_daily', 'RV_weekly', 'RV_monthly']
    significant_vars = []
    for i in range(len(results['beta'])):
        coef = results['beta'][i]
        se = results['se_beta'][i]
        t_stat = coef / se if se > 0 else np.nan
        # Two-tailed p-value
        from scipy.stats import norm
        p_val = 2 * (1 - norm.cdf(np.abs(t_stat))) if np.isfinite(t_stat) else np.nan
        sig = '***' if p_val < 0.01 else ('**' if p_val < 0.05 else ('*' if p_val < 0.1 else ''))
        
        var_name = var_names[i] if i < len(var_names) else f'X{i}'
        print(f"{var_name:<15} {coef:>12.6f} {se:>12.6f} {t_stat:>10.4f} {p_val:>10.6f} {sig:<5}")
        
        # Track significant predictors (excluding intercept)
        if i > 0 and p_val < 0.1:
            significant_vars.append(var_name)
    
    if len(significant_vars) > 0:
        print(f"\nSignificant predictors at 10% level: {', '.join(significant_vars)}")
    else:
        print(f"\nNo significant predictors at 10% level.")
    
    print(f"\n{'-'*70}")
    print("GLAM Parameters (ν):")
    print(f"{'-'*70}")
    for i, nu_val in enumerate(results['nu']):
        se_nu = results['se_nu'][i]
        t_stat = nu_val / se_nu if se_nu > 0 else np.nan
        from scipy.stats import norm
        p_val = 2 * (1 - norm.cdf(np.abs(t_stat))) if np.isfinite(t_stat) else np.nan
        sig = '***' if p_val < 0.01 else ('**' if p_val < 0.05 else ('*' if p_val < 0.1 else ''))
        print(f"nu_{i+1:<11} {nu_val:>12.6f} {se_nu:>12.6f} {t_stat:>10.4f} {p_val:>10.6f} {sig}")
    
    print(f"{'='*70}\n")





def _forecast_single_window(t, df, window_size, horizons, n_nu, beta_bound, use_predictors=None):
    """
    Helper function to forecast for a single time window.
    This function is designed to be parallelized.
    
    Note: Features (RV_daily, RV_weekly, RV_monthly) are in log-RV scale.
          Model predicts RV directly via: E[RV] = exp(X @ beta) * mean_k1
    
    Args:
        use_predictors: List of predictor names to use. If None, uses all predictors.
    """
    # Extract rolling window
    window_data = df.iloc[t-window_size:t]
    
    # Determine which predictors to use
    if use_predictors is None:
        use_predictors = ['RV_daily', 'RV_weekly', 'RV_monthly']
    
    # Prepare training data with selected predictors
    X_train = window_data[use_predictors].values
    # Add intercept
    X_train = np.column_stack([np.ones(len(X_train)), X_train])
    y_train = window_data['RV'].shift(-1).values[:-1]
    X_train = X_train[:-1]
    
    # Remove NaN
    mask = ~(np.isnan(X_train).any(axis=1) | np.isnan(y_train))
    X_train = X_train[mask]
    y_train = y_train[mask]
    
    # Check if we have enough data
    if len(y_train) < 50:
        return None
    
    # Estimate HAR-GLAM model
    try:
        fit_result = estimate_har_glam(X_train, y_train, 
                                      compute_se=False,
                                      beta_bound=beta_bound,
                                      n_nu=n_nu)
        
        if not fit_result['success']:
            return None
        
        beta_hat = fit_result['beta']
        nu_hat = fit_result['nu']
        
        temp_glam = GLAM(alpha=0, s=1, k=1.0, nu=nu_hat)
        mean_k1 = temp_glam.mean()
        
    except:
        return None
    
    # Make forecasts for different horizons
    forecasts_dict = {}
    for h in horizons:
        if t + h >= len(df):
            continue
        
        current_state = df.iloc[t]
        
        if h == 1:
            # One-step-ahead forecast
            # Build X_forecast with only selected predictors
            X_forecast_features = [current_state[pred] for pred in use_predictors]
            X_forecast = np.array([[1] + X_forecast_features])
            
            # Forecast: E[y_i] = k_i * mean_k1
            # where k_i = exp(X @ beta)
            log_k = X_forecast @ beta_hat
            k_forecast = np.exp(log_k[0])
            forecast = k_forecast * mean_k1
            
            actual = df.iloc[t + h]['RV']
            
        else:
            # Multi-step forecast (iterative)
            forecasts_h = []
            for step in range(1, h + 1):
                state_idx = t + step - 1
                
                # Build features dynamically based on selected predictors
                X_f_features = []
                for pred in use_predictors:
                    if step == 1:
                        # First step: use current state (in log-RV scale)
                        X_f_features.append(current_state[pred])
                    else:
                        # For subsequent steps: update features based on predictor type
                        if pred == 'RV_daily':
                            # rv_daily is the log of the previous forecast
                            X_f_features.append(np.log(forecasts_h[-1] + 1e-10))
                        elif pred == 'RV_weekly':
                            # RV_weekly: average of last 5 days (use actual log-RV data where available)
                            historical_log_rvs = df.iloc[max(0, state_idx-4):state_idx]['RV_daily'].values.tolist()
                            log_forecasts_h = [np.log(f + 1e-10) for f in forecasts_h]
                            available_for_weekly = historical_log_rvs + log_forecasts_h
                            X_f_features.append(np.mean(available_for_weekly[-5:]))
                        elif pred == 'RV_monthly':
                            # RV_monthly: average of last 22 days (use actual log-RV data where available)
                            historical_log_rvs_monthly = df.iloc[max(0, state_idx-21):state_idx]['RV_daily'].values.tolist()
                            log_forecasts_h = [np.log(f + 1e-10) for f in forecasts_h]
                            available_for_monthly = historical_log_rvs_monthly + log_forecasts_h
                            X_f_features.append(np.mean(available_for_monthly[-22:]))
                
                X_f = np.array([[1] + X_f_features])
                log_k_f = X_f @ beta_hat
                k_f = np.exp(log_k_f[0])
                
                # Forecast: E[y] = k * mean_k1
                f = k_f * mean_k1
                forecasts_h.append(f)
            
            forecast = np.sum(forecasts_h)
            actual = df.iloc[t+1:t+h+1]['RV'].sum()
        
        forecasts_dict[h] = {
            'forecast': forecast,
            'actual': actual,
            'date': df.index[t + h]
        }
    
    return forecasts_dict


def rolling_window_forecast_glam(df, window_size=1000, horizons=[1, 5, 10], n_nu=1, beta_bound=5.0, n_jobs=-1, use_predictors=None):
    """
    Perform rolling window out-of-sample forecasting with HAR-GLAM model using parallel processing.
    
    Note: Features (RV_daily, RV_weekly, RV_monthly) are in log-RV scale.
          Model predicts RV directly via: E[RV] = exp(X @ beta) * mean_k1
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with RV data
    window_size : int
        Size of rolling window
    horizons : list
        List of forecast horizons
    n_nu : int
        Number of nu parameters
    beta_bound : float
        Bound for beta coefficients
    n_jobs : int
        Number of parallel jobs. -1 means using all available CPUs.
    use_predictors : list, optional
        List of predictor names to use. If None, uses all predictors.
    """
    df = df.dropna(subset=['RV_daily', 'RV_weekly', 'RV_monthly', 'RV'])
    
    results = {h: {'forecasts': [], 'actuals': [], 'dates': []} for h in horizons}
    
    start_idx = window_size
    
    # Default to all predictors if not specified
    if use_predictors is None:
        use_predictors = ['RV_daily', 'RV_weekly', 'RV_monthly']
    
    print(f"\nPerforming rolling window forecasts with HAR-GLAM model...")
    print(f"Window size: {window_size}")
    print(f"Forecast horizons: {horizons} days")
    print(f"GLAM nu parameters: {n_nu}")
    print(f"Using predictors: {use_predictors}")
    print(f"Total forecasts per horizon: {len(df) - start_idx - max(horizons)}")
    print(f"Using parallel processing with n_jobs={n_jobs}")
    
    # Generate list of time indices
    time_indices = list(range(start_idx, len(df) - max(horizons)))
    
    # Parallel execution with progress bar
    forecast_results = Parallel(n_jobs=n_jobs, verbose=10)(
        delayed(_forecast_single_window)(t, df, window_size, horizons, n_nu, beta_bound, use_predictors)
        for t in time_indices
    )
    
    # Aggregate results
    print("\nAggregating results...")
    for forecast_dict in forecast_results:
        if forecast_dict is not None:
            for h in horizons:
                if h in forecast_dict:
                    results[h]['forecasts'].append(forecast_dict[h]['forecast'])
                    results[h]['actuals'].append(forecast_dict[h]['actual'])
                    results[h]['dates'].append(forecast_dict[h]['date'])
    
    return results


def main(dataset='SPY', beta_bound=5.0, run_forecasting=False, save_results=True,
         n_nu=1, n_jobs=-1, data_dir=None, output_dir=None):
    """Run HAR-GLAM analysis: in-sample estimation and optional rolling-window forecasting."""
    output_dir = ensure_output_dir(output_dir)
    print("="*80)
    print(f"LOG-HAR-RV Model with GLAM Distribution - {dataset}")
    print(f"Beta coefficient bounds: [-{beta_bound}, {beta_bound}]")
    print(f"Number of nu parameters: {n_nu}")
    print("="*80)
    
    # Load data
    print("\nLoading data...")
    df = load_rv_data(dataset, data_dir)
    
    print(f"Dataset: {dataset}")
    print(f"Data loaded: {len(df)} observations")
    print(f"Date range: {df.index[0]} to {df.index[-1]}")
    
    # Calculate HAR components from LOG_RV column (features in log scale)
    print("\nCalculating HAR components...")
    df = calculate_har_components(df, rv_col='LOG_RV')
    
    # --- In-sample estimation ---
    print("\n" + "="*80)
    print("PART 1: IN-SAMPLE ESTIMATION (Full Sample)")
    print("="*80)
    
    # Prepare data for in-sample estimation
    df['RV_next'] = df['RV'].shift(-1)
    df_insample = df.dropna(subset=['RV_daily', 'RV_weekly', 'RV_monthly', 'RV_next'])
    X_insample = df_insample[['RV_daily', 'RV_weekly', 'RV_monthly']].values
    # Add intercept
    X_insample = np.column_stack([np.ones(len(X_insample)), X_insample])
    y_insample = df_insample['RV_next'].values
    
    print(f"\nEstimating HAR-GLAM model with {len(y_insample)} observations...")
    print("This may take a few minutes...")
    
    # Estimate model
    insample_results = estimate_har_glam(X_insample, y_insample, compute_se=True, beta_bound=beta_bound, n_nu=n_nu)
    
    # Print results
    if insample_results['success']:
        print_estimation_results(insample_results, model_name="HAR-GLAM (Full Sample)")
    else:
        print(f"\nEstimation failed: {insample_results['message']}")
        return None
    
    # --- Rolling window forecasting ---
    forecast_results = None
    metrics = None
    if run_forecasting:
        print("\n" + "="*80)
        print("PART 2: OUT-OF-SAMPLE FORECASTING (Rolling Window)")
        print("="*80)
        
        # Identify significant predictors from in-sample estimation
        all_preds = ['RV_daily', 'RV_weekly', 'RV_monthly']
        significant_predictors = identify_significant_predictors(
            insample_results.get('p_values_beta', []), all_preds, threshold=0.10)
        
        print(f"\nSignificant predictors (p < 0.10): {significant_predictors}")
        print("These predictors will be used for out-of-sample forecasting.\n")
        
        horizons = [1, 5, 10]
        window_size = 1000
        n_nu = len(insample_results['nu'])
        
        forecast_results = rolling_window_forecast_glam(df,
                                                        window_size=window_size, 
                                                        horizons=horizons,
                                                        n_nu=n_nu,
                                                        beta_bound=beta_bound,
                                                        n_jobs=n_jobs,
                                                        use_predictors=significant_predictors)
        
        # Evaluate forecasts
        print("\nHAR-GLAM Model Forecast Evaluation:")
        metrics = print_forecast_evaluation(forecast_results, horizons)
    
    # --- Save results ---
    if save_results:
        print("\n" + "="*80)
        print("PART 3: SAVING RESULTS")
        print("="*80)
    
        # Save in-sample results
        beta_df = pd.DataFrame({
            'Variable': ['Intercept', 'RV_daily', 'RV_weekly', 'RV_monthly'],
            'Coefficient': insample_results['beta'],
            'Std_Error': insample_results['se_beta']
        })
        
        nu_df = pd.DataFrame({
            'Parameter': [f'nu_{i+1}' for i in range(len(insample_results['nu']))],
            'Value': insample_results['nu'],
            'Std_Error': insample_results['se_nu']
        })
        
        insample_results_df = pd.DataFrame({
            'Date': df_insample.index,
            'Fitted_Values': insample_results['fitted_values'],
            'Actual_Values': y_insample
        })
        
        insample_results_df['Fitted_Values'] = insample_results['fitted_values']
        insample_results_df['Actual_Values'] = y_insample
        
        # Create filename with dataset, beta_bound and n_nu parameters
        fitted_values_filename = f'{output_dir}/{dataset}_HAR_GLAM_insample_fitted_values_beta{beta_bound}_nu{n_nu}.csv'
        results_filename = f'{output_dir}/{dataset}_HAR_GLAM_insample_results_beta{beta_bound}_nu{n_nu}.csv'
        
        insample_results_df.to_csv(fitted_values_filename, index=False)
        
        insample_df = pd.concat([beta_df, nu_df.rename(columns={'Parameter': 'Variable', 'Value': 'Coefficient'})], 
                                ignore_index=True)
        insample_df.to_csv(results_filename, index=False)
        print(f"In-sample results saved to: {dataset}_HAR_GLAM_insample_results_beta{beta_bound}_nu{n_nu}.csv")
    
        # Save out-of-sample forecasts
        if run_forecasting:
            all_preds = ['RV_daily', 'RV_weekly', 'RV_monthly']
            significant_predictors = identify_significant_predictors(
                insample_results.get('p_values_beta', []), all_preds, threshold=0.10)
            predictor_suffix = '_'.join([p.replace('RV_', '') for p in significant_predictors])
            
            for h in horizons:
                if len(forecast_results[h]['forecasts']) > 0:
                    forecast_df = pd.DataFrame({
                        'Date': forecast_results[h]['dates'],
                        'Forecast': forecast_results[h]['forecasts'],
                        'Actual': forecast_results[h]['actuals']
                    })
                    horizon_name = {1: '1day', 5: '1week', 10: '2weeks'}[h]
                    forecast_filename = f'{output_dir}/{dataset}_HAR_GLAM_forecast_{horizon_name}_beta{beta_bound}_nu{n_nu}_{predictor_suffix}.csv'
                    forecast_df.to_csv(forecast_filename, index=False)
                    print(f"Forecast results ({horizon_name}) saved to: {dataset}_HAR_GLAM_forecast_{horizon_name}_beta{beta_bound}_nu{n_nu}_{predictor_suffix}.csv")
            
            # Save evaluation metrics
            if metrics:
                metrics_df = pd.DataFrame(metrics).T
                metrics_df.index.name = 'Horizon'
                # Add information about which predictors were used
                metrics_df['Predictors'] = ', '.join(significant_predictors)
                metrics_filename = f'{output_dir}/{dataset}_HAR_GLAM_forecast_metrics_beta{beta_bound}_nu{n_nu}_{predictor_suffix}.csv'
                metrics_df.to_csv(metrics_filename)
                print(f"Forecast metrics saved to: {dataset}_HAR_GLAM_forecast_metrics_beta{beta_bound}_nu{n_nu}_{predictor_suffix}.csv")
    
    print("\n" + "="*80)
    print("Analysis Complete!")
    print("="*80)
    
    return {
        'insample_results': insample_results,
        'forecast_results': forecast_results if run_forecasting else None,
        'metrics': metrics if run_forecasting else None,
        'data': df,
        'beta_bound': beta_bound
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='HAR-GLAM model analysis.')
    parser.add_argument('--dataset', type=str, default='SPY', choices=['SPY', 'CSI300'])
    parser.add_argument('--beta-bound', type=float, default=5.0,
                        help='Symmetric bound for beta coefficients.')
    parser.add_argument('--n-nu', type=int, default=1,
                        help='Number of nu parameters (GLAM order).')
    parser.add_argument('--n-jobs', type=int, default=-1,
                        help='Parallel jobs for forecasting (-1 = all CPUs).')
    parser.add_argument('--run-forecasting', action='store_true')
    parser.add_argument('--no-save', action='store_true')
    parser.add_argument('--data-dir', type=str, default=None)
    parser.add_argument('--output-dir', type=str, default=None)

    args = parser.parse_args()
    results = main(dataset=args.dataset,
                   beta_bound=args.beta_bound,
                   run_forecasting=args.run_forecasting,
                   save_results=not args.no_save,
                   n_nu=args.n_nu,
                   n_jobs=args.n_jobs,
                   data_dir=args.data_dir,
                   output_dir=args.output_dir)