"""Univariate GLAM_p distribution (see paper Section 2)."""

import numpy as np
from scipy.special import gamma, factorial, gammainc
from typing import Union, Tuple, Dict


class GLAM:
    """Univariate GLAM_p distribution based on generalized Laguerre polynomials.

    Parameters
    ----------
    alpha : float
        Shape parameter.
    s : float
        Scale parameter.
    k : float
        Location/scale parameter.
    nu : array-like
        Laguerre polynomial coefficients (nu_1, ..., nu_p).
    """
    
    def __init__(self, alpha: float, s: float, k: float, nu: Union[list, np.ndarray]):
        self.alpha = alpha
        self.s = s
        self.k = k
        self.nu = np.array(nu) if not isinstance(nu, np.ndarray) else nu
        self.p = len(self.nu)  # Order of the distribution
        
        # Compute and cache the normalization constant
        self._norm_const = self._compute_normalization_constant()
        
    def _generalized_binomial(self, n: float, r: int) -> float:
        """Generalized binomial coefficient C(n, r) for non-integer n."""
        if r == 0:
            return 1.0
        result = 1.0
        for i in range(1, r + 1):
            result *= (n + 1 - i) / i
        return result
    
    def _generalized_laguerre(self, alpha: float, n: int, x: np.ndarray) -> np.ndarray:
        """Evaluate generalized Laguerre polynomial L_n^alpha(x)."""
        x = np.asarray(x)
        L = np.zeros_like(x, dtype=float)
        
        for m in range(n + 1):
            coef = ((-1) ** m) * self._generalized_binomial(n + alpha, n - m) / factorial(m)
            L += coef * (x ** m)
            
        return L
    
    def _compute_gamma_l(self, l: int) -> float:
        """Compute gamma_l(nu, alpha) coefficient (see paper Proposition 2.1)."""
        m = self.p
        a_ijl = np.zeros((m + 1, m + 1))
        
        for i in range(m + 1):
            for j in range(m + 1):
                if abs(i - j) <= l <= i + j:
                    c = 0.0
                    for r in range(max(max(i, j), l), int((i + j + l) / 2) + 1):
                        numerator = gamma(self.alpha + r + 1) * ((-2) ** (i + j + l - 2 * r))
                        denominator = (factorial(r - i) * factorial(r - j) * 
                                      factorial(r - l) * factorial(i + j + l - 2 * r))
                        c += numerator / denominator
                    
                    a_ijl[i, j] = (factorial(l) / gamma(self.alpha + l + 1)) * c
                else:
                    a_ijl[i, j] = 0.0
        
        # Compute [1, ν] * A_l * [1, ν]^T
        nu_extended = np.concatenate([[1], self.nu])
        gamma_k = nu_extended @ a_ijl @ nu_extended.T
        
        return gamma_k
    
    def _compute_normalization_constant(self) -> float:
        """
        Compute the normalization constant c(nu, alpha) for the GLAM distribution.
        
        The normalization constant is:
        c(nu, alpha) = Γ(1 + alpha) + Σ_{j=0}^p nu_j^2 * Γ(alpha + 1 + j) / j!
        
        Returns
        -------
        float
            The normalization constant.
        """
        c = gamma(1 + self.alpha)
        
        for i in range(1, self.p + 1):
            c += (self.nu[i - 1] ** 2) * gamma(self.alpha + 1 + i) / factorial(i)
        
        return c
    
    def pdf(self, x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """PDF of the GLAM distribution (see paper Proposition 2.1)."""
        
        x = np.asarray(x)
        scalar_input = x.ndim == 0
        x = np.atleast_1d(x)
        
        f = np.zeros_like(x, dtype=float)
        z = (x / self.k) ** self.s
        
        base_term = (self.s / self.k) * ((x / self.k) ** (self.s - 1 + self.s * self.alpha)) * np.exp(-z) / self._norm_const
        
        # Sum over l from 0 to 2*p
        for l in range(2 * self.p + 1):
            gamma_l = self._compute_gamma_l(l)
            L_l = self._generalized_laguerre(self.alpha, l, z)
            f += base_term * gamma_l * L_l
        
        return f[0] if scalar_input else f
    
    def cdf(self, x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """CDF of the GLAM distribution (see paper Proposition 2.2)."""
        x = np.asarray(x)
        scalar_input = x.ndim == 0
        x = np.atleast_1d(x)
        F = np.zeros_like(x, dtype=float)
        
        z = (x / self.k) ** self.s
        for l in range(2 * self.p + 1):
            gamma_l = self._compute_gamma_l(l)
            
            for m in range(l + 1):
                # Compute binomial coefficient
                binom_coef = self._generalized_binomial(l + self.alpha, l - m)
                
                # Compute regularized incomplete gamma function
                # gammainc(a, z) in scipy is the regularized lower incomplete gamma
                # We need the regularized upper incomplete gamma: 1 - gammainc(a, z)
                # But we want the actual incomplete gamma, so multiply by Gamma(a)
                gamma_factor = gamma(self.alpha + m + 1)
                incomplete_gamma = gammainc(self.alpha + m + 1, z) * gamma_factor
                
                coef = ((-1) ** m) * binom_coef / factorial(m)
                F += (gamma_l * coef * incomplete_gamma) / self._norm_const
        
        return F[0] if scalar_input else F
    
    def _compute_raw_moment(self, n: int) -> float:
        """Compute the n-th raw moment E[X^n] (see paper Proposition 2.4)."""
        moment = 0.0
        
        for l in range(2 * self.p + 1):
            gamma_l = self._compute_gamma_l(l)
            
            for m in range(l + 1):
                binom_coef = self._generalized_binomial(l + self.alpha, l - m)
                gamma_term = gamma(self.alpha + m + 1 + n / self.s)
                coef = ((-1) ** m) * binom_coef / factorial(m)
                
                moment += gamma_l * coef * gamma_term
        
        moment *= (self.k ** n) / self._norm_const
        
        return moment
    
    def moments(self) -> Dict[str, float]:
        """
        Compute the first four moments and derived statistics.
        
        Returns the following statistics:
        - mean
        - variance
        - skewness
        - kurtosis
        - std: Standard deviation
        - raw_moments: Dictionary of raw moments μ'₁, μ'₂, μ'₃, μ'₄
        
        Returns
        -------
        dict
            Dictionary containing moment statistics.
            
        Notes
        -----
        The central moments are computed from raw moments:
        - μ₂ = μ'₂ - μ'₁²
        - μ₃ = μ'₃ - 3μ'₁μ'₂ + 2μ'₁³
        - μ₄ = μ'₄ - 4μ'₁μ'₃ + 6μ'₁²μ'₂ - 3μ'₁⁴
        
        The standardized moments are:
        - Skewness: γ₁ = μ₃ / σ³
        - Kurtosis: γ₂ = μ₄ / σ⁴
        
        Examples
        --------
        >>> glam = GLAM(alpha=0, s=1, k=1.5, nu=[-0.8240])
        >>> moments = glam.moments()
        >>> print(f"Mean: {moments['mean']:.4f}")
        >>> print(f"Skewness: {moments['skewness']:.4f}")
        """
        # Compute raw moments
        mu1 = self._compute_raw_moment(1)
        mu2 = self._compute_raw_moment(2)
        mu3 = self._compute_raw_moment(3)
        mu4 = self._compute_raw_moment(4)
        
        # Compute central moments
        variance = mu2 - mu1 ** 2
        mu3_central = mu3 - 3 * mu1 * mu2 + 2 * (mu1 ** 3)
        mu4_central = mu4 - 4 * mu1 * mu3 + 6 * (mu1 ** 2) * mu2 - 3 * (mu1 ** 4)
        
        # Check validity
        if variance <= 0 or mu1 <= 0:
            return {
                'mean': np.inf,
                'variance': np.inf,
                'std': np.inf,
                'skewness': np.inf,
                'kurtosis': np.inf,
                'raw_moments': {'mu1': mu1, 'mu2': mu2, 'mu3': mu3, 'mu4': mu4}
            }
        
        # Compute standardized moments
        std = np.sqrt(variance)
        skewness = mu3_central / (variance ** 1.5)
        kurtosis = mu4_central / (variance ** 2)
        
        # Check kurtosis validity (must satisfy kurtosis >= skewness² + 1)
        if kurtosis <= 0 or (kurtosis - skewness ** 2 - 1) <= 0:
            return {
                'mean': np.inf,
                'variance': np.inf,
                'std': np.inf,
                'skewness': np.inf,
                'kurtosis': np.inf,
                'raw_moments': {'mu1': mu1, 'mu2': mu2, 'mu3': mu3, 'mu4': mu4}
            }
        
        return {
            'mean': mu1,
            'variance': variance,
            'std': std,
            'skewness': skewness,
            'kurtosis': kurtosis,
            'raw_moments': {'mu1': mu1, 'mu2': mu2, 'mu3': mu3, 'mu4': mu4}
        }
    
    def mean(self) -> float:
        """Return E[X]."""
        # Only compute the first raw moment
        mu1 = self._compute_raw_moment(1)
        
        if mu1 <= 0:
            return np.inf
        
        return mu1
    
    def variance(self) -> float:
        """Return Var(X)."""
        # Only compute first and second raw moments
        mu1 = self._compute_raw_moment(1)
        mu2 = self._compute_raw_moment(2)
        
        # Compute variance
        variance = mu2 - mu1**2
        
        if variance <= 0 or mu1 <= 0:
            return np.inf
        
        return variance
    
    def skewness(self) -> float:
        """Return skewness of the distribution."""
        # Compute first three raw moments
        mu1 = self._compute_raw_moment(1)
        mu2 = self._compute_raw_moment(2)
        mu3 = self._compute_raw_moment(3)
        
        # Compute central moments
        variance = mu2 - mu1**2
        mu3_central = mu3 - 3*mu1*mu2 + 2*(mu1**3)
        
        # Check validity
        if variance <= 0 or mu1 <= 0:
            return np.inf
        
        # Compute skewness
        skewness = mu3_central / (variance**1.5)
        
        return skewness
    
    def kurtosis(self) -> float:
        """Return kurtosis of the distribution (not excess kurtosis)."""
        # Compute all four raw moments
        mu1 = self._compute_raw_moment(1)
        mu2 = self._compute_raw_moment(2)
        mu3 = self._compute_raw_moment(3)
        mu4 = self._compute_raw_moment(4)
        
        # Compute central moments
        variance = mu2 - mu1**2
        mu3_central = mu3 - 3*mu1*mu2 + 2*(mu1**3)
        mu4_central = mu4 - 4*mu1*mu3 + 6*(mu1**2)*mu2 - 3*(mu1**4)
        
        # Check validity
        if variance <= 0 or mu1 <= 0:
            return np.inf
        
        # Compute standardized moments
        skewness = mu3_central / (variance**1.5)
        kurtosis = mu4_central / (variance**2)
        
        # Check kurtosis validity (must satisfy kurtosis >= skewness² + 1)
        if kurtosis <= 0 or (kurtosis - skewness**2 - 1) <= 0:
            return np.inf
        
        return kurtosis
    
    def hazard(self, x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Hazard function h(x) = f(x) / (1 - F(x))."""
        x = np.asarray(x)
        scalar_input = x.ndim == 0
        
        f = self.pdf(x)
        F = self.cdf(x)
        
        # Compute hazard function
        # Handle numerical issues when F is close to 1
        survival = 1 - F
        survival = np.maximum(survival, 1e-16)  # Avoid division by zero
        
        h = f / survival
        
        return h if not scalar_input else float(h)
    
    def summary(self) -> str:
        """Return formatted summary of distribution parameters and moments."""
        moments = self.moments()
        
        summary_str = f"""
        GLAM_{self.p} Distribution Summary
        {'=' * 50}

        Parameters:
          alpha = {self.alpha}
          scale = {self.s}
          location = {self.k}
          nu = {self.nu}

        Moments:
          Mean      = {moments['mean']:.6f}
          Variance  = {moments['variance']:.6f}
          Std. Dev. = {moments['std']:.6f}
          Skewness  = {moments['skewness']:.6f}
          Kurtosis  = {moments['kurtosis']:.6f}

        Normalization constant c(nu, alpha) = {self._norm_const:.6f}
        {'=' * 50}
        """
        return summary_str
    
    def rvs(self, size: int = 1, random_state: int = None) -> Union[float, np.ndarray]:
        """Generate random samples via inverse CDF (bisection)."""
        if random_state is not None:
            np.random.seed(random_state)
        
        # Generate uniform random numbers
        u = np.random.uniform(0, 1, size)
        
        # Inverse CDF method (numerical inversion using bisection)
        samples = np.zeros(size)
        
        for i in range(size):
            # Use bisection to find x such that CDF(x) = u[i]
            # Search range: [0.001, 20] should cover most probability mass
            x_lower, x_upper = 0.001, 20.0
            
            # Bisection method
            while x_upper - x_lower > 1e-6:
                x_mid = (x_lower + x_upper) / 2
                cdf_mid = self.cdf(x_mid)
                
                if cdf_mid < u[i]:
                    x_lower = x_mid
                else:
                    x_upper = x_mid
            
            samples[i] = (x_lower + x_upper) / 2
        
        # Return scalar if size=1, otherwise return array
        return samples[0] if size == 1 else samples
    
    def __repr__(self) -> str:
        """String representation of the GLAM distribution."""
        return f"GLAM_{self.p}(α={self.alpha}, s={self.s}, k={self.k}, ν={self.nu})"


