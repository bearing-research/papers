# @name Two kinds of random features
import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import LinearOperator, cg


class Fourier:
    """Waves in random directions. The inner product of two rows comes close to the Gaussian kernel,
    exp(-width |x - y|^2)."""

    mostly_empty = False

    def __init__(self, d, count, width, seed=0):
        rng = np.random.default_rng(seed)
        self.directions = np.sqrt(2 * width) * rng.standard_normal((d, count))
        self.shifts = rng.uniform(0, 2 * np.pi, count)

    def __call__(self, x):
        return np.sqrt(2 / len(self.shifts)) * np.cos(x @ self.directions + self.shifts)


class Binning:
    """Random grids. Two rows are close if they often fall into the same cell. The inner product
    comes close to the Laplace kernel, exp(-width |x - y|), with |x - y| summed over columns."""

    mostly_empty = True

    def __init__(self, d, count, width, seed=0):
        rng = np.random.default_rng(seed)
        self.pitch = rng.gamma(2, 1 / width, (count, d))
        self.shifts = rng.uniform(0, self.pitch)
        self.hashes = rng.integers(1, 2**63, d, dtype=np.uint64) | np.uint64(1)
        self.cells = None

    def __call__(self, x):
        """One column for each cell that held a row the first time this was called."""
        first, columns, start = self.cells is None, [], 0
        if first:
            self.cells = []
        for n, (pitch, shift) in enumerate(zip(self.pitch, self.shifts, strict=True)):
            cell = np.floor((x - shift) / pitch).astype(np.int64).astype(np.uint64) @ self.hashes
            if first:
                self.cells.append(np.unique(cell))
            known = self.cells[n]
            at = np.minimum(np.searchsorted(known, cell), len(known) - 1)
            columns.append(np.where(known[at] == cell, start + at, -1))
            start += len(known)
        columns = np.stack(columns, axis=1).ravel()
        rows = np.repeat(np.arange(len(x)), len(self.pitch))
        there = columns >= 0
        value = np.full(there.sum(), 1 / np.sqrt(len(self.pitch)))
        return sparse.csr_matrix((value, (rows[there], columns[there])), (len(x), start))


def summed(features, x, y):
    """What ridge regression needs to know of the rows, however firmly the weights are held."""
    if features.mostly_empty:
        return features(x)
    size = len(features.shifts)
    inner, pull = np.zeros((size, size)), np.zeros(size)
    for some in np.array_split(np.arange(len(x)), len(x) // 20000 + 1):
        seen = features(x[some])
        inner += seen.T @ seen
        pull += seen.T @ y[some]
    return inner, pull


def ridge(sums, y, hold):
    """Ridge regression: least squares, with the weights held back."""
    if sparse.issparse(sums):
        size = sums.shape[1]
        bend = LinearOperator((size, size), lambda w: sums.T @ (sums @ w) + hold * w)
        return cg(bend, sums.T @ y, rtol=1e-4, maxiter=500)[0]
    inner, pull = sums
    return cho_solve(cho_factor(inner + hold * np.eye(len(inner)), overwrite_a=True), pull)
