"""Shared NSC-MP utilities: psi_mp with caching."""

import numpy as np
from scipy import integrate

_PSI_CACHE = {}


def mp_density(x, gamma):
    """Evaluate the continuous Marchenko–Pastur density.

    For support endpoints lo and hi = (1 ± sqrt(gamma))**2, the density
    inside the support is sqrt((hi - x) * (x - lo)) / (2 * pi * gamma * x).

    Args:
        x: Scalar evaluation point. The density is zero outside the support.
        gamma: Aspect ratio n/M in (0, 1], where n is the shorter side.

    Returns:
        Density at x. For gamma = 1 the lower edge x = 0 is singular.
    """
    lp = (1 + np.sqrt(gamma)) ** 2
    lm = (1 - np.sqrt(gamma)) ** 2
    if x < lm or x > lp:
        return 0.0
    return np.sqrt((lp - x) * (x - lm)) / (2 * np.pi * gamma * x)


def xavier_sigma(m, n):
    """Compute the Xavier/Glorot standard deviation.

    Args:
        m: First matrix dimension.
        n: Second matrix dimension.

    Returns:
        sqrt(2 / (m + n)) for dimensions with positive sum.
    """
    return np.sqrt(2.0 / (m + n))


he_sigma = xavier_sigma


def psi_mp(m, n, sigma=None):
    """Compute Marchenko–Pastur spectral capacity.

    The expectation uses MP aspect ratio N/M with N = min(m, n). The cache
    keys use the input dimension order and sigma rounded to 10 decimal places.
    For a 0-by-0 matrix, pass an explicit sigma to bypass Xavier scaling.

    Args:
        m: First matrix dimension.
        n: Second matrix dimension.
        sigma: Gaussian standard deviation, or None for Xavier scaling.

    Returns:
        N * E[log(1 + sigma**2 * M * X)] with M = max(m, n) and X drawn from
        the MP law. A zero-sized matrix scores zero if a scale can be resolved.
    """
    if sigma is None:
        sigma = xavier_sigma(m, n)
    key = (m, n, round(sigma, 10))
    if key in _PSI_CACHE:
        return _PSI_CACHE[key]
    if m < n:
        m, n = n, m
    if n == 0 or m == 0:
        _PSI_CACHE[key] = 0.0
        return 0.0
    gamma = n / m
    lp = (1 + np.sqrt(gamma)) ** 2
    lm = (1 - np.sqrt(gamma)) ** 2
    s2m = sigma**2 * m

    def integrand(x):
        """Evaluate the log spectral term weighted by MP density."""
        d = mp_density(x, gamma)
        return np.log(1 + s2m * x) * d if d > 0 else 0.0

    # Multiply the spectral expectation by the number of singular values.
    val = n * integrate.quad(integrand, lm, lp, limit=200)[0]
    _PSI_CACHE[key] = val
    return val
