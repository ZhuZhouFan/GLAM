"""Multivariate GLAM_p distribution (see paper Section 3)."""

import numpy as np
from scipy.special import gamma, factorial, gammainc
from typing import Union, List, Tuple, Dict
from glam_distribution import GLAM


class MultivariateGLAM:
    """Multivariate GLAM_p distribution with independent marginals.

    Parameters
    ----------
    theta_bar : list of dicts
        Parameter dicts per dimension, each with keys: alpha, s, k, nu.
    """
    
    def __init__(self, theta_bar: List[Dict]):
        self.m = len(theta_bar)  # Dimension
        self.theta = []
        self.p = []
        
        # Store parameters for each dimension
        for i, params in enumerate(theta_bar):
            theta_i = {
                'alpha': params['alpha'],
                's': params['s'],
                'k': params['k'],
                'nu': np.array(params['nu']) if not isinstance(params['nu'], np.ndarray) else params['nu']
            }
            self.theta.append(theta_i)
            self.p.append(len(theta_i['nu']))  # Order p_i
        
        # Create helper univariate GLAM objects for internal computations
        # (only for computing gamma_l and Laguerre polynomials)
        self._glam_helpers = []
        for i in range(self.m):
            glam_i = GLAM(
                alpha=self.theta[i]['alpha'],
                s=self.theta[i]['s'],
                k=self.theta[i]['k'],
                nu=self.theta[i]['nu']
            )
            self._glam_helpers.append(glam_i)
    
    def _f0(self, x: float, i: int) -> float:
        """
        Compute f_0(x; theta_i) as defined in equation (2.3):
        
        Parameters
        ----------
        x : float
            Point at which to evaluate density 
        i : int
            Dimension index (0-based)
            
        Returns
        -------
        float
            Value of f₀(xᵢ; θᵢ)
        """
        alpha_i = self.theta[i]['alpha']
        s_i = self.theta[i]['s']
        k_i = self.theta[i]['k']
        
        z = (x / k_i) ** s_i
        
        numerator = (s_i / (k_i ** (s_i * (alpha_i + 1)))) * (x ** (s_i * (alpha_i + 1) - 1)) * np.exp(-z)
        denominator = gamma(alpha_i + 1)
        
        f0 = numerator / denominator
        
        return f0
    
    def _compute_w_p_i(self, x: float, i: int) -> float:
        """
        Compute wₚᵢ(xᵢ; θᵢ) using equation (5.3):
        
        wₚᵢ(xᵢ; θᵢ) = Γ(αᵢ+1) / [∑ⱼ₌₀^pᵢ νᵢⱼ² Γ(j+αᵢ+1)/j!] * ∑ₗ₌₀^(2pᵢ) γₗ^(αᵢ)(νᵢ) Lₗ^(αᵢ)((xᵢ/kᵢ)^sᵢ)
        
        Parameters
        ----------
        x : float
            Point at which to evaluate wₚᵢ
        i : int
            Dimension index (0-based)
            
        Returns
        -------
        float
            Value of wₚᵢ(xᵢ; θᵢ)
        """
        alpha_i = self.theta[i]['alpha']
        s_i = self.theta[i]['s']
        k_i = self.theta[i]['k']
        nu_i = self.theta[i]['nu']
        p_i = self.p[i]
        
        z = (x / k_i) ** s_i
        
        # Compute denominator: ∑ⱼ₌₀^pᵢ νᵢⱼ² Γ(j+αᵢ+1)/j!
        denom = gamma(alpha_i + 1)  # j=0 term with ν₀ = 1
        for j in range(1, p_i + 1):
            denom += (nu_i[j - 1] ** 2) * gamma(j + alpha_i + 1) / factorial(j)
        
        # Compute sum: ∑ₗ₌₀^(2pᵢ) γₗ^(αᵢ)(νᵢ) Lₗ^(αᵢ)(z)
        sum_term = 0.0
        for l in range(2 * p_i + 1):
            gamma_l = self._glam_helpers[i]._compute_gamma_l(l)
            L_l = self._glam_helpers[i]._generalized_laguerre(alpha_i, l, z)
            sum_term += gamma_l * L_l
        
        # Compute wₚᵢ
        w_p_i = gamma(alpha_i + 1) / denom * sum_term
        
        return w_p_i
    
    def pdf(self, x: Union[List, np.ndarray]) -> float:
        """
        Compute the joint probability density function.
        
        Parameters
        ----------
        x : array-like of length m
            Point at which to evaluate the PDF
            
        Returns
        -------
        float
            Joint PDF value at x
            
        Examples
        --------
        >>> mglam = MultivariateGLAM(theta_bar)
        >>> mglam.pdf([1.0, 1.5])
        """
        x = np.asarray(x)
        
        if len(x) != self.m:
            raise ValueError(f"Input dimension {len(x)} does not match distribution dimension {self.m}")
        
        # Compute product: ∏ᵢ₌₁ᵐ f₀(xᵢ; θᵢ)
        f0_product = 1.0
        for i in range(self.m):
            f0_product *= self._f0(x[i], i)
        
        # Compute sum: ∑ᵢ₌₁ᵐ wₚᵢ(xᵢ; θᵢ)
        w_sum = 0.0
        for i in range(self.m):
            w_sum += self._compute_w_p_i(x[i], i)
        
        # Joint PDF
        pdf_val = (1.0 / self.m) * f0_product * w_sum
        
        return pdf_val
    
    def _P_lower_incomplete_gamma(self, z: float, a: float) -> float:
        """
        Compute P(z, a) = lower incomplete gamma function.
        
        P(z, a) = ∫₀^z t^(a-1) exp(-t) dt
        
        Using scipy: P(z, a) = gammainc(a, z) * Γ(a)
        
        Parameters
        ----------
        z : float
            Upper limit of integration
        a : float
            Parameter
            
        Returns
        -------
        float
            Value of P(z, a)
        """
        return gammainc(a, z) * gamma(a)
    
    def cdf(self, x: Union[List, np.ndarray]) -> float:
        """
        Compute the joint cumulative distribution function.
        
        From Proposition 5.1:
        F_p(x; θ̄) = (1/m) * ∑ᵢ₌₁ᵐ [Fₚᵢ(xᵢ; θᵢ) * ∏_{t=1,t≠i}ᵐ P((xₜ/kₜ)^sₜ, αₜ+1) / Γ(αₜ+1)]
        
        Parameters
        ----------
        x : array-like of length m
            Point at which to evaluate the CDF
            
        Returns
        -------
        float
            Joint CDF value at x
            
        Examples
        --------
        >>> mglam = MultivariateGLAM(theta_bar)
        >>> mglam.cdf([1.0, 1.5])
        """
        x = np.asarray(x)
        
        if len(x) != self.m:
            raise ValueError(f"Input dimension {len(x)} does not match distribution dimension {self.m}")
        
        cdf_val = 0.0
        
        for i in range(self.m):
            # Compute Fₚᵢ(xᵢ; θᵢ) using the univariate CDF from Proposition 2.2
            F_pi = self._glam_helpers[i].cdf(x[i])
            
            # Compute product: ∏_{t=1,t≠i}ᵐ P((xₜ/kₜ)^sₜ, αₜ+1) / Γ(αₜ+1)
            prod_term = 1.0
            for t in range(self.m):
                if t != i:
                    alpha_t = self.theta[t]['alpha']
                    s_t = self.theta[t]['s']
                    k_t = self.theta[t]['k']
                    
                    z_t = (x[t] / k_t) ** s_t
                    P_t = self._P_lower_incomplete_gamma(z_t, alpha_t + 1)
                    prod_term *= P_t / gamma(alpha_t + 1)
            
            cdf_val += F_pi * prod_term
        
        cdf_val /= self.m
        
        return cdf_val
    
    def marginal_pdf(self, x: float, i: int) -> float:
        """
        Compute the marginal PDF for dimension i.
        
        From Proposition 5.2:
        f_p^(i)(xᵢ; θᵢ) = f₀(xᵢ; θᵢ) * [(m-1)/m + (1/m) * wₚᵢ(xᵢ; θᵢ)]
        
        Parameters
        ----------
        x : float
            Point at which to evaluate the marginal PDF
        i : int
            Dimension index (0-based)
            
        Returns
        -------
        float
            Marginal PDF value at x for dimension i
            
        Examples
        --------
        >>> mglam = MultivariateGLAM(theta_bar)
        >>> mglam.marginal_pdf(1.0, 0)  # Marginal PDF of first dimension at x=1.0
        """
        if i < 0 or i >= self.m:
            raise ValueError(f"Dimension index {i} out of range [0, {self.m-1}]")
        
        f0 = self._f0(x, i)
        w_p_i = self._compute_w_p_i(x, i)
        
        marginal = f0 * ((self.m - 1) / self.m + (1.0 / self.m) * w_p_i)
        
        return marginal
    
    def cross_moment(self, r: Union[List, np.ndarray]) -> float:
        """
        Compute the cross moment.
        
        Parameters
        ----------
        r : array-like of length m
            Vector of exponents
            
        Returns
        -------
        float
            Cross moment value
            
        Examples
        --------
        >>> mglam = MultivariateGLAM(theta_bar)
        >>> # Compute E[X_1 * X_2]
        >>> mglam.cross_moment([1, 1])
        """
        r = np.asarray(r)
        
        if len(r) != self.m:
            raise ValueError(f"Input dimension {len(r)} does not match distribution dimension {self.m}")
        
        # Product of kᵢ^rᵢ
        k_prod = np.prod([self.theta[i]['k'] ** r[i] for i in range(self.m)])
        
        # Sum over i
        sum_term = 0.0
        for i in range(self.m):
            alpha_i = self.theta[i]['alpha']
            s_i = self.theta[i]['s']
            k_i = self.theta[i]['k']
            nu_i = self.theta[i]['nu']
            p_i = self.p[i]
            
            # Compute denominator for dimension i: ∑ⱼ₌₀^pᵢ νᵢⱼ² Γ(j+αᵢ+1)/j!
            denom_i = gamma(alpha_i + 1)
            for j in range(1, p_i + 1):
                denom_i += (nu_i[j - 1] ** 2) * gamma(j + alpha_i + 1) / factorial(j)
            
            # Inner sum over l
            inner_sum = 0.0
            for l in range(2 * p_i + 1):
                gamma_l = self._glam_helpers[i]._compute_gamma_l(l)
                
                # Sum over b
                b_sum = 0.0
                for b in range(l + 1):
                    binom_coef = self._glam_helpers[i]._generalized_binomial(l + alpha_i, l - b)
                    gamma_term = gamma(alpha_i + b + r[i] / s_i + 1)
                    b_sum += ((-1) ** b) * binom_coef * gamma_term / factorial(b)
                
                inner_sum += gamma_l * b_sum
            
            # Product over t ≠ i
            prod_term = 1.0
            for t in range(self.m):
                if t != i:
                    alpha_t = self.theta[t]['alpha']
                    s_t = self.theta[t]['s']
                    prod_term *= gamma(alpha_t + r[t] / s_t + 1) / gamma(alpha_t + 1)
            
            sum_term += (inner_sum / denom_i) * prod_term
        
        moment = (k_prod / self.m) * sum_term
        
        return moment
    
    def mean(self) -> np.ndarray:
        """
        Compute the mean vector of the multivariate distribution.
        
        Returns
        -------
        np.ndarray
            Mean vector of length m
            
        Examples
        --------
        >>> mglam = MultivariateGLAM(theta_bar)
        >>> mean = mglam.mean()
        """
        mean_vec = np.zeros(self.m)
        for i in range(self.m):
            r = np.zeros(self.m)
            r[i] = 1
            mean_vec[i] = self.cross_moment(r)
        return mean_vec
    
    def variance(self) -> np.ndarray:
        """
        Compute the variance vector (diagonal of covariance matrix).
        
        Returns
        -------
        np.ndarray
            Variance vector of length m
            
        Examples
        --------
        >>> mglam = MultivariateGLAM(theta_bar)
        >>> var = mglam.variance()
        """
        mean_vec = self.mean()
        var_vec = np.zeros(self.m)
        
        for i in range(self.m):
            r = np.zeros(self.m)
            r[i] = 2
            E_X2 = self.cross_moment(r)
            var_vec[i] = E_X2 - mean_vec[i] ** 2
        
        return var_vec
    
    def covariance(self, i: int, j: int) -> float:
        """
        Compute the covariance between dimensions i and j.
        
        Parameters
        ----------
        i : int
            First dimension index (0-based)
        j : int
            Second dimension index (0-based)
            
        Returns
        -------
        float
            Covariance between dimensions i and j
            
        Examples
        --------
        >>> mglam = MultivariateGLAM(theta_bar)
        >>> cov_01 = mglam.covariance(0, 1)
        """
        if i == j:
            return self.variance()[i]
        
        r = np.zeros(self.m)
        r[i] = 1
        r[j] = 1
        E_XiXj = self.cross_moment(r)
        
        # E[Xᵢ] and E[Xⱼ]
        mean_vec = self.mean()
        
        cov = E_XiXj - mean_vec[i] * mean_vec[j]
        
        return cov
    
    def coskewness(self, i: int, j: int) -> float:
        """
        Compute coskewness of dimension i w.r.t. dimension j:
        E[(X_i - E[X_i])^2 (X_j - E[X_j])] / (Var(X_i) * sqrt(Var(X_j)))
        
        Parameters
        ----------
        i : int
            First dimension index (0-based), used for the squared term
        j : int
            Second dimension index (0-based), used for the linear term
            
        Returns
        -------
        float
            Coskewness value
        """
        mean_vec = self.mean()
        var_vec = self.variance()
        var_i = var_vec[i]
        var_j = var_vec[j]
        mu_i = mean_vec[i]
        mu_j = mean_vec[j]
        
        r_ij = np.zeros(self.m)
        r_ij[i] = 1
        r_ij[j] = 1
        E_ij = self.cross_moment(r_ij)
        
        r_i2_j = np.zeros(self.m)
        r_i2_j[i] = 2
        r_i2_j[j] = 1
        E_i2j = self.cross_moment(r_i2_j)
        
        # E[(X_i - mu_i)^2 (X_j - mu_j)] = E[X_i^2 X_j] - 2*mu_i*E[X_i*X_j] - Var(X_i)*mu_j
        numerator = E_i2j - 2 * mu_i * E_ij - var_i * mu_j
        
        denom = var_i * np.sqrt(var_j)
        if denom < 1e-15:
            return np.nan
        return numerator / denom
    
    def covariance_matrix(self) -> np.ndarray:
        """
        Compute the full covariance matrix.
        
        Returns
        -------
        np.ndarray
            Covariance matrix of shape (m, m)
            
        Examples
        --------
        >>> mglam = MultivariateGLAM(theta_bar)
        >>> cov_matrix = mglam.covariance_matrix()
        """
        cov_matrix = np.zeros((self.m, self.m))
        
        for i in range(self.m):
            for j in range(i, self.m):
                cov_ij = self.covariance(i, j)
                cov_matrix[i, j] = cov_ij
                cov_matrix[j, i] = cov_ij
        
        return cov_matrix
    
    def correlation_matrix(self) -> np.ndarray:
        """
        Compute the correlation matrix.
        
        Returns
        -------
        np.ndarray
            Correlation matrix of shape (m, m)
            
        Examples
        --------
        >>> mglam = MultivariateGLAM(theta_bar)
        >>> corr_matrix = mglam.correlation_matrix()
        """
        cov_matrix = self.covariance_matrix()
        std_vec = np.sqrt(np.diag(cov_matrix))
        
        corr_matrix = cov_matrix / np.outer(std_vec, std_vec)
        
        return corr_matrix
    
    def summary(self) -> str:
        """
        Generate a summary string of the multivariate distribution.
        
        Returns
        -------
        str
            Formatted summary
            
        Examples
        --------
        >>> mglam = MultivariateGLAM(theta_bar)
        >>> print(mglam.summary())
        """
        mean_vec = self.mean()
        var_vec = self.variance()
        cov_matrix = self.covariance_matrix()
        corr_matrix = self.correlation_matrix()
        
        summary_str = f"""
        Multivariate GLAM Distribution Summary
        {'=' * 60}
        
        Dimension: m = {self.m}
        Orders: p = {self.p}
        
        Marginal Parameters:
        """
        
        for i in range(self.m):
            summary_str += f"\n  Dimension {i+1}: alpha={self.theta[i]['alpha']}, s={self.theta[i]['s']}, k={self.theta[i]['k']:.4f}, nu={self.theta[i]['nu']}"
        
        summary_str += f"""
        
        Mean Vector:
          {mean_vec}
        
        Variance Vector:
          {var_vec}
        
        Covariance Matrix:
        {cov_matrix}
        
        Correlation Matrix:
        {corr_matrix}
        {'=' * 60}
        """
        
        return summary_str
    
    def __repr__(self) -> str:
        """String representation of the multivariate GLAM distribution."""
        return f"MultivariateGLAM(m={self.m}, p={self.p})"


# Example usage and testing
