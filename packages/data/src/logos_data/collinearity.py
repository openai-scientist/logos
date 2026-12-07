"""Variance inflation factors of the columns of a design."""

from __future__ import annotations

import numpy as np

#: The factor of a column that the others reproduce exactly.
VIF_CAP = 1_000_000.0


def factors(design: np.ndarray) -> list[float]:
    """The factor of each column of ``design`` (rows by columns, no intercept column): from the
    R squared of that column on the others and an intercept, capped at ``VIF_CAP``. One column has
    nothing to be explained by and gets 1."""
    n, p = design.shape
    spread = design.std(axis=0)
    z = (design - design.mean(axis=0)) / np.where(spread > 0, spread, 1.0)
    out: list[float] = []
    for j in range(p):
        if p == 1:
            out.append(1.0)
            continue
        others = np.delete(z, j, axis=1)
        beta, *_ = np.linalg.lstsq(others, z[:, j], rcond=None)
        residual = float(((z[:, j] - others @ beta) ** 2).sum())
        total = float((z[:, j] ** 2).sum())
        unexplained = residual / total if total > 0 else 1.0
        out.append(VIF_CAP if unexplained <= 1.0 / VIF_CAP else min(1.0 / unexplained, VIF_CAP))
    return out
