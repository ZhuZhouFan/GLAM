"""Multivariate HAR-GLAM model: MHAR with multivariate GLAM_p innovations."""

import pandas as pd
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import inv
from multivariate_glam import MultivariateGLAM
from tqdm import tqdm
from utils import (calculate_har_components, load_rv_data, ensure_output_dir,
                   identify_significant_predictors_multivariate,
                   print_multivariate_forecast_evaluation)
import argparse
import os
from joblib import Parallel, delayed


def mhar_glam_loglikelihood(params, X, Y, n_nu_per_dim):
    """
    Compute negative log-likelihood for Multivariate HAR-GLAM model.
    
    
    Args:
        params: [beta_1, ..., beta_m, nu_1, ..., nu_m] where
                beta_j has length p (number of regressors)
                nu_j has length n_nu_per_dim[j]
        X: Design matrix (n x p), features in log-RV scale (same for all dimensions)
        Y: Target matrix (n x m), RV values for m dimensions
        n_nu_per_dim: List of nu parameter counts for each dimension
    
    Returns:
        Negative log-likelihood (for minimization)
    """
    n, p = X.shape
    m = Y.shape[1]  # Number of dimensions
    
    # Extract parameters
    idx = 0
    
    # Extract beta parameters (p parameters per dimension)
    betas = []
    for j in range(m):
        beta_j = params[idx:idx+p]
        betas.append(beta_j)
        idx += p
    
    # Extract nu parameters
    nus = []
    for j in range(m):
        nu_j = params[idx:idx+n_nu_per_dim[j]]
        nus.append(np.array(nu_j))
        idx += n_nu_per_dim[j]
    
    try:
        # Compute k_ij for each observation and dimension
        log_k = np.zeros((n, m))
        k_matrix = np.zeros((n, m))
        
        for j in range(m):
            log_k[:, j] = X @ betas[j]
            k_matrix[:, j] = np.exp(log_k[:, j])
        
        # Check for valid k values
        if np.any(k_matrix <= 0) or np.any(~np.isfinite(k_matrix)):
            return 1e10
        
        # Compute log-likelihood
        loglik_total = 0.0
        
        for i in range(n):
            # Create theta_bar for this observation
            theta_bar_i = []
            for j in range(m):
                theta_bar_i.append({
                    'alpha': 0,
                    's': 1,
                    'k': k_matrix[i, j],
                    'nu': nus[j]
                })
            
            # Create multivariate GLAM
            mglam_i = MultivariateGLAM(theta_bar_i)
            
            # Compute joint PDF
            y_i = Y[i, :]
            pdf_i = mglam_i.pdf(y_i)
            
            log_pdf_i = np.log(pdf_i + 1e-10)
            
            if not np.isfinite(log_pdf_i):
                return 1e10
            
            loglik_total += log_pdf_i
        
        return -loglik_total  # Return negative for minimization
        
    except Exception as e:
        return 1e10


def estimate_mhar_glam(X, Y, n_nu_per_dim=[1, 1], initial_params=None,
                       method='L-BFGS-B', compute_se=True, beta_bound=5.0):
    """
    Estimate Multivariate HAR-GLAM model parameters via maximum likelihood.
    
    Args:
        X: Design matrix (n x p), includes intercept, features in log-RV scale
        Y: Target matrix (n x m), RV values for m dimensions
        n_nu_per_dim: List of nu parameter counts for each dimension
        initial_params: Initial parameter values
        method: Optimization method
        compute_se: Whether to compute standard errors
        beta_bound: Bounds for beta parameters
    
    Returns:
        Dictionary with estimation results
    """
    n, p = X.shape
    m = Y.shape[1]
    
    # Count total parameters
    n_beta_total = p * m  # p betas per dimension
    n_nu_total = sum(n_nu_per_dim)
    n_params = n_beta_total + n_nu_total
    
    # Default initial values
    if initial_params is None:
        initial_params = np.zeros(n_params)
    
    # Bounds
    bounds = []
    # Beta parameters
    for j in range(m):
        for k in range(p):
            bounds.append((-beta_bound, beta_bound))
    # Nu parameters
    for j in range(m):
        for k in range(n_nu_per_dim[j]):
            bounds.append((-5, 5))
    
    print(f"  Estimating {m}-dimensional model with {n_params} parameters...")
    print(f"  Beta params: {n_beta_total}, Nu params: {n_nu_total}")
    
    # Optimize
    result = minimize(
        mhar_glam_loglikelihood,
        x0=initial_params,
        args=(X, Y, n_nu_per_dim),
        method=method,
        bounds=bounds,
        options={'maxiter': 1000, 'disp': False}
    )
    
    # Extract parameters
    idx = 0
    betas = []
    for j in range(m):
        beta_j = result.x[idx:idx+p]
        betas.append(beta_j)
        idx += p
    
    nus = []
    for j in range(m):
        nu_j = result.x[idx:idx+n_nu_per_dim[j]]
        nus.append(nu_j)
        idx += n_nu_per_dim[j]
    
    output = {
        'params': result.x,
        'betas': betas,
        'nus': nus,
        'loglik': -result.fun,
        'success': result.success,
        'message': result.message,
        'n_obs': n,
        'n_dims': m,
        'n_params': n_params,
        'n_beta_per_dim': p,
        'n_nu_per_dim': n_nu_per_dim
    }
    
    # Compute baseline means (with all k=1)
    if result.success:
        theta_bar_baseline = []
        for j in range(m):
            theta_bar_baseline.append({
                'alpha': 0,
                's': 1,
                'k': 1.0,
                'nu': np.array(nus[j])
            })
        
        mglam_baseline = MultivariateGLAM(theta_bar_baseline)
        baseline_means = mglam_baseline.mean()
        output['baseline_means'] = baseline_means
        
        # Compute fitted values: E[Y_ij] = k_ij × baseline_j
        log_k_fitted = np.zeros((n, m))
        k_fitted = np.zeros((n, m))
        fitted_values = np.zeros((n, m))
        
        for j in range(m):
            log_k_fitted[:, j] = X @ betas[j]
            k_fitted[:, j] = np.exp(log_k_fitted[:, j])
            fitted_values[:, j] = k_fitted[:, j] * baseline_means[j]
        
        output['fitted_values'] = fitted_values
        output['residuals'] = Y - fitted_values
        
        # Compute R-squared for each dimension
        r_squared = []
        adj_r_squared = []
        
        for j in range(m):
            valid_mask = np.isfinite(fitted_values[:, j]) & np.isfinite(Y[:, j])
            if np.sum(valid_mask) >= 10:
                y_valid = Y[valid_mask, j]
                fitted_valid = fitted_values[valid_mask, j]
                
                ss_res = np.sum((y_valid - fitted_valid)**2)
                ss_tot = np.sum((y_valid - np.mean(y_valid))**2)
                
                if ss_tot > 1e-10:
                    r2 = 1 - (ss_res / ss_tot)
                    n_valid = np.sum(valid_mask)
                    adj_r2 = 1 - (1 - r2) * (n_valid - 1) / (n_valid - p - 1)
                else:
                    r2 = np.nan
                    adj_r2 = np.nan
            else:
                r2 = np.nan
                adj_r2 = np.nan
            
            r_squared.append(r2)
            adj_r_squared.append(adj_r2)
        
        output['r_squared'] = r_squared
        output['adj_r_squared'] = adj_r_squared
    else:
        output['baseline_means'] = np.full(m, np.nan)
        output['fitted_values'] = np.full((n, m), np.nan)
        output['residuals'] = np.full((n, m), np.nan)
        output['r_squared'] = [np.nan] * m
        output['adj_r_squared'] = [np.nan] * m
    
    # Compute asymptotic standard errors
    if compute_se and result.success:
        print("  Computing standard errors...")
        se = compute_mhar_glam_se(result.x, X, Y, n_nu_per_dim)
        output['se'] = se
        
        # Split SE into betas and nus
        idx = 0
        se_betas = []
        for j in range(m):
            se_beta_j = se[idx:idx+p]
            se_betas.append(se_beta_j)
            idx += p
        
        se_nus = []
        for j in range(m):
            se_nu_j = se[idx:idx+n_nu_per_dim[j]]
            se_nus.append(se_nu_j)
            idx += n_nu_per_dim[j]
        
        output['se_betas'] = se_betas
        output['se_nus'] = se_nus
        
        # Compute p-values for beta coefficients
        from scipy.stats import norm
        p_values_betas = []
        for j in range(m):
            p_vals_j = np.zeros(p)
            for i in range(p):
                t_stat = output['betas'][j][i] / se_betas[j][i] if se_betas[j][i] > 0 else np.nan
                p_vals_j[i] = 2 * (1 - norm.cdf(np.abs(t_stat))) if np.isfinite(t_stat) else np.nan
            p_values_betas.append(p_vals_j)
        
        output['p_values_betas'] = p_values_betas
    else:
        output['se'] = np.full(n_params, np.nan)
        output['se_betas'] = [np.full(p, np.nan) for _ in range(m)]
        output['se_nus'] = [np.full(n_nu_per_dim[j], np.nan) for j in range(m)]
        output['p_values_betas'] = [np.full(p, np.nan) for _ in range(m)]
    
    # Compute information criteria
    output['aic'] = 2 * n_params - 2 * output['loglik']
    output['bic'] = np.log(n) * n_params - 2 * output['loglik']
    
    return output


def compute_mhar_glam_se(params, X, Y, n_nu_per_dim, maxlags=5, use_proportional=True):
    """
    Compute Newey-West HAC robust standard errors for Multivariate HAR-GLAM model.
    
    Uses sandwich estimator: Var(θ) = H^(-1) * S * H^(-1)
    where H is the Hessian and S is the Newey-West HAC covariance matrix.
    """
    n, p = X.shape
    m = Y.shape[1]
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
        Y_i = Y[i:i+1, :]
        
        for j in range(n_params):
            params_plus = params.copy()
            params_minus = params.copy()
            params_plus[j] += epsilon[j]
            params_minus[j] -= epsilon[j]
            
            loglik_plus = -mhar_glam_loglikelihood(params_plus, X_i, Y_i, n_nu_per_dim)
            loglik_minus = -mhar_glam_loglikelihood(params_minus, X_i, Y_i, n_nu_per_dim)
            
            gradients[i, j] = (loglik_plus - loglik_minus) / (2 * epsilon[j])
    
    # Compute Newey-West HAC covariance matrix S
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
        return mhar_glam_loglikelihood(p, X, Y, n_nu_per_dim)
    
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


def _get_significant_predictors(results, threshold=0.10):
    """Wrapper to call utils.identify_significant_predictors_multivariate."""
    all_preds = ['RV_daily_SPY', 'RV_daily_CSI', 'RV_weekly_SPY', 'RV_weekly_CSI',
                 'RV_monthly_SPY', 'RV_monthly_CSI']
    if 'p_values_betas' not in results:
        print("Warning: p-values not available, using all predictors.")
        return all_preds
    return identify_significant_predictors_multivariate(
        results['p_values_betas'], all_preds, threshold=threshold)


def print_estimation_results(results, dim_names=None):
    """Print formatted estimation results for multivariate model."""
    print(f"\n{'='*90}")
    print(f"Multivariate HAR-GLAM Model Estimation Results")
    print(f"{'='*90}")
    print(f"Number of observations: {results['n_obs']}")
    print(f"Number of dimensions: {results['n_dims']}")
    print(f"Total parameters: {results['n_params']}")
    print(f"Log-likelihood: {results['loglik']:.4f}")
    print(f"AIC: {results['aic']:.4f}")
    print(f"BIC: {results['bic']:.4f}")
    
    if dim_names is None:
        dim_names = [f"Dim{j+1}" for j in range(results['n_dims'])]
    
    var_names = ['Intercept', 'RV_daily_SPY', 'RV_daily_CSI', 'RV_weekly_SPY', 'RV_weekly_CSI',
                 'RV_monthly_SPY', 'RV_monthly_CSI']
    has_se = 'se_betas' in results and results['se_betas'] is not None
    
    for j in range(results['n_dims']):
        print(f"\n{'-'*90}")
        print(f"Dimension {j+1}: {dim_names[j]}")
        print(f"{'-'*90}")
        print(f"R-squared: {results['r_squared'][j]:.6f}")
        print(f"Adjusted R-squared: {results['adj_r_squared'][j]:.6f}")
        print(f"Baseline mean (k=1): {results['baseline_means'][j]:.6f}")
        
        print(f"\nRegression Coefficients (β_{j+1}):")
        if has_se:
            print(f"{'Variable':<15} {'Coefficient':>12} {'Std Error':>12} {'t-stat':>10} {'p-value':>10} {'Sig':<5}")
            print(f"{'-'*75}")
            
            beta_j = results['betas'][j]
            se_beta_j = results['se_betas'][j]
            p_vals_j = results['p_values_betas'][j]
            
            significant_vars = []
            for i in range(len(beta_j)):
                coef = beta_j[i]
                se = se_beta_j[i]
                t_stat = coef / se if se > 0 else np.nan
                p_val = p_vals_j[i]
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
        else:
            print(f"{'Variable':<15} {'Coefficient':>12}")
            print(f"{'-'*30}")
            
            beta_j = results['betas'][j]
            for i in range(len(beta_j)):
                var_name = var_names[i] if i < len(var_names) else f'X{i}'
                print(f"{var_name:<15} {beta_j[i]:>12.6f}")
        
        print(f"\nGLAM Parameters (ν_{j+1}):")
        if has_se:
            nu_j = results['nus'][j]
            se_nu_j = results['se_nus'][j]
            for i, nu_val in enumerate(nu_j):
                se_nu = se_nu_j[i]
                t_stat = nu_val / se_nu if se_nu > 0 else np.nan
                from scipy.stats import norm
                p_val = 2 * (1 - norm.cdf(np.abs(t_stat))) if np.isfinite(t_stat) else np.nan
                sig = '***' if p_val < 0.01 else ('**' if p_val < 0.05 else ('*' if p_val < 0.1 else ''))
                print(f"nu_{i+1:<11} {nu_val:>12.6f} {se_nu:>12.6f} {t_stat:>10.4f} {p_val:>10.6f} {sig}")
        else:
            nu_j = results['nus'][j]
            for i, nu_val in enumerate(nu_j):
                print(f"nu_{i+1:<11} {nu_val:>12.6f}")
    
    print(f"{'='*90}\n")


def _forecast_single_window_multivariate(t, df_merged, window_size, horizons, n_nu_per_dim, beta_bound, use_predictors=None):
    """
    Helper function to forecast for a single time window in multivariate setting.
    
    Args:
        t: Current time index
        df_merged: DataFrame with merged CSI300 and SPY data
        window_size: Size of rolling window
        horizons: List of forecast horizons
        n_nu_per_dim: Number of nu parameters per dimension
        beta_bound: Bound for beta coefficients
        use_predictors: List of predictor names to use. If None, uses all predictors.
    """
    # Extract rolling window
    window_data = df_merged.iloc[t-window_size:t]
    
    # Determine which predictors to use
    if use_predictors is None:
        use_predictors = ['RV_daily_SPY', 'RV_daily_CSI', 'RV_weekly_SPY', 'RV_weekly_CSI',
                         'RV_monthly_SPY', 'RV_monthly_CSI']
    
    # Prepare training data with selected predictors
    X_train = window_data[use_predictors].values
    X_train = np.column_stack([np.ones(len(X_train)), X_train])
    
    # Target: next day RV for both CSI300 and SPY
    Y_train = window_data[['RV_SPY_next', 'RV_CSI_next']].values[:-1]
    X_train = X_train[:-1]
    
    # Remove NaN
    mask = ~(np.isnan(X_train).any(axis=1) | np.isnan(Y_train).any(axis=1))
    X_train = X_train[mask]
    Y_train = Y_train[mask]
    
    # Check if we have enough data
    if len(Y_train) < 50:
        return None
    
    # Estimate multivariate HAR-GLAM model
    try:
        fit_result = estimate_mhar_glam(
            X_train, Y_train,
            n_nu_per_dim=n_nu_per_dim,
            beta_bound=beta_bound,
            compute_se=False
        )
        
        if not fit_result['success']:
            return None
        
        betas = fit_result['betas']
        baseline_means = fit_result['baseline_means']
        
    except:
        return None
    
    # Make forecasts for different horizons
    forecasts_dict = {}
    for h in horizons:
        if t + h >= len(df_merged):
            continue
        
        current_state = df_merged.iloc[t]
        
        if h == 1:
            # One-step-ahead forecast
            # Build X_forecast with only selected predictors
            X_forecast_features = [current_state[pred] for pred in use_predictors]
            X_forecast = np.array([[1] + X_forecast_features])
            
            # Forecast for each dimension: E[Y_ij] = k_ij * baseline_j
            forecasts_h = []
            for j in range(len(betas)):
                log_k = X_forecast @ betas[j]
                k_forecast = np.exp(log_k[0])
                forecast_j = k_forecast * baseline_means[j]
                forecasts_h.append(forecast_j)
            
            actuals_h = [df_merged.iloc[t + h]['RV_SPY'], 
                        df_merged.iloc[t + h]['RV_CSI']]
            
        else:
            # Multi-step forecast (iterative approach)
            forecasts_cumulative = [[], []]  # [SPY forecasts, CSI forecasts]
            
            for step in range(1, h + 1):
                state_idx = t + step - 1
                
                # Build features dynamically based on selected predictors
                X_f_features = []
                for pred in use_predictors:
                    if step == 1:
                        # First step: use current state (in log-RV scale)
                        X_f_features.append(current_state[pred])
                    else:
                        # For subsequent steps: update features based on predictor type and market
                        # SPY features
                        if pred == 'RV_daily_SPY':
                            # RV_daily_SPY is the log of the previous SPY forecast
                            X_f_features.append(np.log(forecasts_cumulative[0][-1] + 1e-10))
                        elif pred == 'RV_weekly_SPY':
                            # RV_weekly_SPY: average of last 5 days
                            historical_log_rvs = df_merged.iloc[max(0, state_idx-4):state_idx]['RV_daily_SPY'].values.tolist()
                            log_forecasts_h = [np.log(f + 1e-10) for f in forecasts_cumulative[0]]
                            available_for_weekly = historical_log_rvs + log_forecasts_h
                            X_f_features.append(np.mean(available_for_weekly[-5:]))
                        elif pred == 'RV_monthly_SPY':
                            # RV_monthly_SPY: average of last 22 days
                            historical_log_rvs_monthly = df_merged.iloc[max(0, state_idx-21):state_idx]['RV_daily_SPY'].values.tolist()
                            log_forecasts_h = [np.log(f + 1e-10) for f in forecasts_cumulative[0]]
                            available_for_monthly = historical_log_rvs_monthly + log_forecasts_h
                            X_f_features.append(np.mean(available_for_monthly[-22:]))
                        # CSI features
                        elif pred == 'RV_daily_CSI':
                            # RV_daily_CSI is the log of the previous CSI forecast
                            X_f_features.append(np.log(forecasts_cumulative[1][-1] + 1e-10))
                        elif pred == 'RV_weekly_CSI':
                            # RV_weekly_CSI: average of last 5 days
                            historical_log_rvs = df_merged.iloc[max(0, state_idx-4):state_idx]['RV_daily_CSI'].values.tolist()
                            log_forecasts_h = [np.log(f + 1e-10) for f in forecasts_cumulative[1]]
                            available_for_weekly = historical_log_rvs + log_forecasts_h
                            X_f_features.append(np.mean(available_for_weekly[-5:]))
                        elif pred == 'RV_monthly_CSI':
                            # RV_monthly_CSI: average of last 22 days
                            historical_log_rvs_monthly = df_merged.iloc[max(0, state_idx-21):state_idx]['RV_daily_CSI'].values.tolist()
                            log_forecasts_h = [np.log(f + 1e-10) for f in forecasts_cumulative[1]]
                            available_for_monthly = historical_log_rvs_monthly + log_forecasts_h
                            X_f_features.append(np.mean(available_for_monthly[-22:]))
                
                X_f = np.array([[1] + X_f_features])
                
                for j in range(len(betas)):
                    log_k_f = X_f @ betas[j]
                    k_f = np.exp(log_k_f[0])
                    f_j = k_f * baseline_means[j]
                    forecasts_cumulative[j].append(f_j)
            
            forecasts_h = [np.sum(forecasts_cumulative[j]) for j in range(len(betas))]
            actuals_h = [df_merged.iloc[t+1:t+h+1]['RV_SPY'].sum(),
                        df_merged.iloc[t+1:t+h+1]['RV_CSI'].sum()]
        
        forecasts_dict[h] = {
            'forecast_SPY': forecasts_h[0],
            'forecast_CSI': forecasts_h[1],
            'actual_SPY': actuals_h[0],
            'actual_CSI': actuals_h[1],
            'date': df_merged.index[t + h]
        }
    
    return forecasts_dict


def rolling_window_forecast_mglam(df_merged, window_size=1000, horizons=[1, 5, 10], 
                                   n_nu_per_dim=[1, 1], beta_bound=5.0, n_jobs=-1, use_predictors=None):
    """
    Perform rolling window out-of-sample forecasting with Multivariate HAR-GLAM model.
    
    Args:
        df_merged: DataFrame with merged CSI300 and SPY data
        window_size: Size of rolling window
        horizons: List of forecast horizons
        n_nu_per_dim: Number of nu parameters per dimension
        beta_bound: Bound for beta coefficients
        n_jobs: Number of parallel jobs. -1 means using all available CPUs.
        use_predictors: List of predictor names to use. If None, uses all predictors.
    """
    results = {h: {'forecasts_SPY': [], 'forecasts_CSI': [], 
                   'actuals_SPY': [], 'actuals_CSI': [], 'dates': []} 
               for h in horizons}
    
    start_idx = window_size
    
    # Default to all predictors if not specified
    if use_predictors is None:
        use_predictors = ['RV_daily_SPY', 'RV_daily_CSI', 'RV_weekly_SPY', 'RV_weekly_CSI',
                         'RV_monthly_SPY', 'RV_monthly_CSI']
    
    print(f"\nPerforming rolling window forecasts with Multivariate HAR-GLAM model...")
    print(f"Window size: {window_size}")
    print(f"Forecast horizons: {horizons} days")
    print(f"Using predictors: {use_predictors}")
    print(f"Total forecasts per horizon: {len(df_merged) - start_idx - max(horizons)}")
    print(f"Using parallel processing with n_jobs={n_jobs}")
    
    # Generate list of time indices
    time_indices = list(range(start_idx, len(df_merged) - max(horizons)))
    
    # Parallel execution with progress bar
    forecast_results = Parallel(n_jobs=n_jobs, verbose=10)(
        delayed(_forecast_single_window_multivariate)(t, df_merged, window_size, horizons, n_nu_per_dim, beta_bound, use_predictors)
        for t in time_indices
    )
    
    # Aggregate results
    print("\nAggregating results...")
    for forecast_dict in forecast_results:
        if forecast_dict is not None:
            for h in horizons:
                if h in forecast_dict:
                    results[h]['forecasts_SPY'].append(forecast_dict[h]['forecast_SPY'])
                    results[h]['forecasts_CSI'].append(forecast_dict[h]['forecast_CSI'])
                    results[h]['actuals_SPY'].append(forecast_dict[h]['actual_SPY'])
                    results[h]['actuals_CSI'].append(forecast_dict[h]['actual_CSI'])
                    results[h]['dates'].append(forecast_dict[h]['date'])
    
    return results




def main(beta_bound=10.0, n_nu=1, save_results=True, run_forecasting=False,
         window_size=1000, n_jobs=50, data_dir=None, output_dir=None):
    """Run multivariate HAR-GLAM analysis on SPY + CSI300."""
    output_dir = ensure_output_dir(output_dir)

    print("="*90)
    print("Multivariate HAR-GLAM Regression Model")
    print(f"Beta coefficient bounds: [-{beta_bound}, {beta_bound}]")
    print(f"Number of nu parameters per dimension: {n_nu}")
    print("="*90)

    print("\nLoading data...")
    df_csi = load_rv_data('CSI300', data_dir)
    df_csi = calculate_har_components(df_csi, rv_col='LOG_RV')
    print(f"CSI300: {len(df_csi)} observations, {df_csi.index[0]} to {df_csi.index[-1]}")

    df_spy = load_rv_data('SPY', data_dir)
    df_spy = calculate_har_components(df_spy, rv_col='LOG_RV')
    print(f"SPY: {len(df_spy)} observations, {df_spy.index[0]} to {df_spy.index[-1]}")
    
    # Merge on common dates
    print("\nMerging datasets on common dates...")
    df_merged = pd.merge(
        df_csi[['RV', 'RV_daily', 'RV_weekly', 'RV_monthly']],
        df_spy[['RV', 'RV_daily', 'RV_weekly', 'RV_monthly']],
        left_index=True,
        right_index=True,
        suffixes=('_CSI', '_SPY'),
        how='inner'
    )
    
    print(f"Merged data: {len(df_merged)} observations")
    print(f"Date range: {df_merged.index[0]} to {df_merged.index[-1]}")
    
    # Prepare data for estimation
    print("\nPreparing data for estimation...")
    df_merged['RV_SPY_next'] = df_merged['RV_SPY'].shift(-1)
    df_merged['RV_CSI_next'] = df_merged['RV_CSI'].shift(-1)
    
    df_insample = df_merged.dropna()
        
    # Design matrix X (arranged as: SPY_daily, CSI_daily, SPY_weekly, CSI_weekly, SPY_monthly, CSI_monthly)
    X_insample = df_insample[['RV_daily_SPY', 'RV_daily_CSI', 'RV_weekly_SPY', 'RV_weekly_CSI',
                               'RV_monthly_SPY', 'RV_monthly_CSI']].values
    X_insample = np.column_stack([np.ones(len(X_insample)), X_insample])
    
    # Target matrix Y (SPY first, then CSI300)
    Y_insample = df_insample[['RV_SPY_next', 'RV_CSI_next']].values
    
    print(f"X shape: {X_insample.shape}")
    print(f"Y shape: {Y_insample.shape} (SPY and CSI300)")
    print(f"Estimation sample: {len(Y_insample)} observations")
    
    # Estimate model
    print("\n" + "="*90)
    print("ESTIMATING MULTIVARIATE HAR-GLAM MODEL")
    print("="*90)
    
    n_nu_per_dim = [n_nu, n_nu]
    
    results = estimate_mhar_glam(
        X_insample,
        Y_insample,
        n_nu_per_dim=n_nu_per_dim,
        beta_bound=beta_bound,
        compute_se=True
    )
    
    # Print results
    if results['success']:
        print_estimation_results(results, dim_names=['SPY', 'CSI300'])
    else:
        print(f"\nEstimation failed: {results['message']}")
        return None
    
    # Forecasting
    if run_forecasting:
        print("\n" + "="*90)
        print("PART 2: OUT-OF-SAMPLE FORECASTING (Rolling Window)")
        print("="*90)
        
        # Identify significant predictors from in-sample estimation
        significant_predictors = _get_significant_predictors(results, threshold=0.10)
        
        print(f"\nSignificant predictors (p < 0.10) across dimensions: {significant_predictors}")
        print("These predictors will be used for out-of-sample forecasting.\n")
        
        horizons = [1, 5, 10]
        forecast_results = rolling_window_forecast_mglam(
            df_merged,
            window_size=1000,
            horizons=horizons,
            n_nu_per_dim=n_nu_per_dim,
            beta_bound=beta_bound,
            n_jobs=n_jobs,
            use_predictors=significant_predictors
        )
        
        # Print forecast evaluation
        print("\nMultivariate HAR-GLAM Model Forecast Evaluation:")
        print_multivariate_forecast_evaluation(forecast_results, horizons, dim_names=('SPY', 'CSI300'))
        
        # Save forecast results
        if save_results:
            # Create predictor suffix for filenames
            predictor_suffix = '_'.join([p.replace('RV_', '') for p in significant_predictors])
            
            for h in horizons:
                forecast_df = pd.DataFrame({
                    'Date': forecast_results[h]['dates'],
                    'SPY_Forecast': forecast_results[h]['forecasts_SPY'],
                    'SPY_Actual': forecast_results[h]['actuals_SPY'],
                    'CSI300_Forecast': forecast_results[h]['forecasts_CSI'],
                    'CSI300_Actual': forecast_results[h]['actuals_CSI']
                })
                
                horizon_name = {1: '1day', 5: '1week', 10: '2weeks'}[h]
                forecast_filename = f'{output_dir}/MHAR_GLAM_forecasts_{horizon_name}_beta{beta_bound}_nu{n_nu}_{predictor_suffix}.csv'
                forecast_df.to_csv(forecast_filename, index=False)
                print(f"Forecasts ({horizon_name}) saved to: {forecast_filename}")
    
    # Save results
    if save_results:
        print("\n" + "="*90)
        print("SAVING RESULTS")
        print("="*90)
        
        # Save parameter estimates
        params_data = []
        for j, dim_name in enumerate(['SPY', 'CSI300']):
            var_names = ['Intercept', 'RV_daily_SPY', 'RV_daily_CSI', 'RV_weekly_SPY', 'RV_weekly_CSI',
                        'RV_monthly_SPY', 'RV_monthly_CSI']
            for i, beta_val in enumerate(results['betas'][j]):
                params_data.append({
                    'Dimension': dim_name,
                    'Parameter_Type': 'Beta',
                    'Variable': var_names[i] if i < len(var_names) else f'X{i}',
                    'Value': beta_val
                })
            
            for i, nu_val in enumerate(results['nus'][j]):
                params_data.append({
                    'Dimension': dim_name,
                    'Parameter_Type': 'Nu',
                    'Variable': f'nu_{i+1}',
                    'Value': nu_val
                })
        
        params_df = pd.DataFrame(params_data)
        params_filename = f'{output_dir}/MHAR_GLAM_params_beta{beta_bound}_nu{n_nu}.csv'
        params_df.to_csv(params_filename, index=False)
        print(f"Parameters saved to: {params_filename}")
        
        # Save fitted values
        fitted_df = pd.DataFrame({
            'Date': df_insample.index,
            'SPY_Actual': Y_insample[:, 0],
            'SPY_Fitted': results['fitted_values'][:, 0],
            'CSI300_Actual': Y_insample[:, 1],
            'CSI300_Fitted': results['fitted_values'][:, 1]
        })
        
        fitted_filename = f'{output_dir}/MHAR_GLAM_fitted_beta{beta_bound}_nu{n_nu}.csv'
        fitted_df.to_csv(fitted_filename, index=False)
        print(f"Fitted values saved to: {fitted_filename}")
        
        # Save summary statistics
        summary_data = {
            'Dimension': ['SPY', 'CSI300'],
            'R_squared': results['r_squared'],
            'Adj_R_squared': results['adj_r_squared'],
            'Baseline_Mean': results['baseline_means'],
            'N_Obs': [results['n_obs']] * 2,
            'Loglik': [results['loglik']] * 2,
            'AIC': [results['aic']] * 2,
            'BIC': [results['bic']] * 2
        }
        
        summary_df = pd.DataFrame(summary_data)
        summary_filename = f'{output_dir}/MHAR_GLAM_summary_beta{beta_bound}_nu{n_nu}.csv'
        summary_df.to_csv(summary_filename, index=False)
        print(f"Summary saved to: {summary_filename}")
    
    print("\n" + "="*90)
    print("Analysis Complete!")
    print("="*90)
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Multivariate HAR-GLAM model analysis.')
    parser.add_argument('--beta-bound', type=float, default=10.0)
    parser.add_argument('--n-nu', type=int, default=1)
    parser.add_argument('--save-results', action='store_true')
    parser.add_argument('--run-forecasting', action='store_true')
    parser.add_argument('--window-size', type=int, default=1000)
    parser.add_argument('--n-jobs', type=int, default=50)
    parser.add_argument('--data-dir', type=str, default=None)
    parser.add_argument('--output-dir', type=str, default=None)
    args = parser.parse_args()
    main(beta_bound=args.beta_bound, n_nu=args.n_nu,
         save_results=args.save_results, run_forecasting=args.run_forecasting,
         window_size=args.window_size, n_jobs=args.n_jobs,
         data_dir=args.data_dir, output_dir=args.output_dir)

