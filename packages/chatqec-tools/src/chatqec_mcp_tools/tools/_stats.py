"""Small exact statistics for failure counts (no SciPy dependency)."""

from __future__ import annotations

import math

_Z95 = 1.959963984540054


def wilson95(k: int, n: int) -> tuple[float, float]:
    """95% Wilson score interval for k failures in n shots."""
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    den = 1 + _Z95**2 / n
    centre = (p + _Z95**2 / (2 * n)) / den
    half = _Z95 * math.sqrt(p * (1 - p) / n + _Z95**2 / (4 * n * n)) / den
    low = 0.0 if k == 0 else max(0.0, centre - half)
    high = 1.0 if k == n else min(1.0, centre + half)
    return low, high


def _log_comb(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def fisher_two_sided(k1: int, n1: int, k2: int, n2: int) -> float:
    """Two-sided Fisher exact test that two failure rates (k1/n1, k2/n2) are equal.

    Sums the hypergeometric probabilities of every table with the same margins that is no
    more likely than the observed one (the usual two-sided definition).
    """
    total_k, total_n = k1 + k2, n1 + n2
    lo, hi = max(0, total_k - n2), min(total_k, n1)
    denom = _log_comb(total_n, total_k)

    def logp(x: int) -> float:
        return _log_comb(n1, x) + _log_comb(n2, total_k - x) - denom

    observed = logp(k1)
    p = sum(math.exp(lp) for x in range(lo, hi + 1) if (lp := logp(x)) <= observed + 1e-7)
    return min(1.0, p)
