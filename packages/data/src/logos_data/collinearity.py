"""Variance inflation factors of the columns of a design."""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular

#: The factor of a column that the others reproduce exactly.
VIF_CAP = 1_000_000.0


def factors(design: np.ndarray) -> list[float]:
    """The factor of each column of ``design`` (rows by columns, no intercept column): from the
    R squared of that column on the others and an intercept, capped at ``VIF_CAP``. One column has
    nothing to be explained by and gets 1.

    All columns are read at once from one QR of the standardised design: the residual of column j
    on the others is 1 / (R⁻¹ R⁻ᵀ)_jj. A design the others reproduce exactly, or nearly, is read
    column by column instead, as least squares do it."""
    n, p = design.shape
    if p == 1:
        return [1.0]
    spread = design.std(axis=0)
    z = (design - design.mean(axis=0)) / np.where(spread > 0, spread, 1.0)
    r = np.linalg.qr(z, mode="r")
    diagonal = np.abs(np.diag(r))
    # a column nearly a sum of the others (under one part in 10^6 of it unexplained, the cap)
    # makes R nearly singular: it is read the plain way
    if (spread <= 0).any() or diagonal.min() <= np.sqrt(n) * 1e-4:
        return [_one(z, j) for j in range(p)]
    inverse = solve_triangular(r, np.eye(p), lower=False)
    total = (z**2).sum(axis=0)
    return [_capped(float(1.0 / (inverse[j] @ inverse[j]) / total[j])) for j in range(p)]


def _one(z: np.ndarray, j: int) -> float:
    others = np.delete(z, j, axis=1)
    beta, *_ = np.linalg.lstsq(others, z[:, j], rcond=None)
    residual = float(((z[:, j] - others @ beta) ** 2).sum())
    total = float((z[:, j] ** 2).sum())
    return _capped(residual / total if total > 0 else 1.0)


def _capped(unexplained: float) -> float:
    return VIF_CAP if unexplained <= 1.0 / VIF_CAP else min(1.0 / unexplained, VIF_CAP)
