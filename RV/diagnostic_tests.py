"""Diagnostic tests for model residuals: Q(M), Q^2(M), and GOF (see paper Section 4)."""

import numpy as np
from scipy.stats import chi2
from statsmodels.stats.diagnostic import acorr_ljungbox
import warnings


def compute_q_statistic(z, M=15):
    """
    Ljung-Box Q(M) statistic for z-sequence.

    Q(M) = n(n+2) Σ_{m=1}^{M} ρ̂²_{1,m} / (n-m)
    Under H0 (independence): Q(M) ~ χ²_M

    Returns
    -------
    q_stat : float
    p_value : float
    """
    z = np.asarray(z).flatten()
    z = z[~np.isnan(z)]
    if len(z) < M + 10:
        return np.nan, np.nan
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        lb = acorr_ljungbox(z, lags=[M], return_df=True)
    q_stat = lb['lb_stat'].iloc[0]
    p_value = lb['lb_pvalue'].iloc[0]
    return float(q_stat), float(p_value)


def compute_q2_statistic(z, M=15):
    """
    Ljung-Box Q²(M) statistic for z²-sequence.

    Q²(M) = n(n+2) Σ_{m=1}^{M} ρ̂²_{2,m} / (n-m)
    Under H0 (independence): Q²(M) ~ χ²_M

    Returns
    -------
    q2_stat : float
    p_value : float
    """
    z = np.asarray(z).flatten()
    z = z[~np.isnan(z)]
    z2 = z ** 2
    if len(z2) < M + 10:
        return np.nan, np.nan
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        lb = acorr_ljungbox(z2, lags=[M], return_df=True)
    q2_stat = lb['lb_stat'].iloc[0]
    p_value = lb['lb_pvalue'].iloc[0]
    return float(q2_stat), float(p_value)


def compute_gof_statistic(z, B=None):
    """
    Pearson goodness-of-fit test for uniformity of z.

    GOF = Σ_{j=1}^{B} (b_j - np)² / (np), p = 1/B
    Under H0 (z ~ U(0,1)): GOF ~ χ²_{B-1}

    Parameters
    ----------
    z : array-like
        PIT values in [0, 1]
    B : int, optional
        Number of bins. If None, use Sturges: B = ceil(1 + log2(n))

    Returns
    -------
    gof_stat : float
    p_value : float
    """
    z = np.asarray(z).flatten()
    z = z[~np.isnan(z)]
    z = z[(z >= 0) & (z <= 1)]
    n = len(z)
    if n < 20:
        return np.nan, np.nan
    if B is None:
        B = max(2, int(np.ceil(1 + np.log2(n))))
    B = min(B, n // 2)
    if B < 2:
        return np.nan, np.nan
    # Equal-width bins [0, 1/B), [1/B, 2/B), ..., [(B-1)/B, 1]
    bins = np.linspace(0, 1, B + 1)
    counts, _ = np.histogram(z, bins=bins)
    expected = n / B
    if expected < 5:
        return np.nan, np.nan
    gof_stat = np.sum((counts - expected) ** 2 / expected)
    p_value = 1 - chi2.cdf(gof_stat, B - 1)
    return float(gof_stat), float(p_value)


def compute_all_diagnostics(z, M=15, B=None):
    """
    Compute Q(M), Q²(M), and GOF statistics for z-sequence.

    Parameters
    ----------
    z : array-like
        PIT values (should be iid U(0,1) under correct model)
    M : int
        Number of lags for Ljung-Box
    B : int, optional
        Number of bins for GOF

    Returns
    -------
    dict with keys: Q_M, Q_M_pval, Q2_M, Q2_M_pval, GOF, GOF_pval, N
    """
    z = np.asarray(z).flatten()
    n = len(z[~np.isnan(z)])
    q_stat, q_pval = compute_q_statistic(z, M)
    q2_stat, q2_pval = compute_q2_statistic(z, M)
    gof_stat, gof_pval = compute_gof_statistic(z, B)
    return {
        f'Q{M}': q_stat,
        f'Q{M}_pval': q_pval,
        f'Q2_{M}': q2_stat,
        f'Q2_{M}_pval': q2_pval,
        'GOF': gof_stat,
        'GOF_pval': gof_pval,
        'N': n,
    }
