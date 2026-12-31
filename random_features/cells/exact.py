# @name The machine with the kernel itself
from scipy.spatial.distance import cdist


def kernel(kind, x, y, width):
    """How close each row of x is to each row of y, some rows at a time to save memory."""
    out = np.empty((len(x), len(y)))
    for start in range(0, len(x), 2000):
        some = slice(start, start + 2000)
        if kind == "laplace":
            far = cdist(x[some], y, "cityblock")
        else:
            far = (x[some] ** 2).sum(axis=1)[:, None] + (y**2).sum(axis=1) - 2 * x[some] @ y.T
        out[some] = np.exp(-width * np.maximum(far, 0))
    return out


class Exact:
    """Ridge regression with the kernel. It keeps every row it learned from."""

    def __init__(self, kind, width, hold):
        self.kind, self.width, self.hold = kind, width, hold

    def prepare(self, x, y):
        """The part of learning that is the same for every hold."""
        return kernel(self.kind, x, x, self.width)

    def fit(self, x, y, prepared=None):
        self.known, self.mean = x, y.mean()
        bend = self.prepare(x, y) if prepared is None else prepared.copy()
        bend[np.diag_indices(len(bend))] += self.hold
        factor = cho_factor(bend.T, lower=True, overwrite_a=True, check_finite=False)
        self.weights = cho_solve(factor, y - self.mean, check_finite=False)
        return self

    def predict(self, x):
        return self.mean + kernel(self.kind, x, self.known, self.width) @ self.weights


class Quick:
    """Ridge regression on random features. It keeps one weight for each."""

    def __init__(self, kind, count, width, hold, seed=0):
        self.kind, self.count, self.width, self.hold, self.seed = kind, count, width, hold, seed

    def prepare(self, x, y):
        self.features = self.kind(x.shape[1], self.count, self.width, self.seed)
        return summed(self.features, x, y - y.mean())

    def fit(self, x, y, prepared=None):
        self.mean = y.mean()
        sums = self.prepare(x, y) if prepared is None else prepared
        self.weights = ridge(sums, y - self.mean, self.hold)
        return self

    def predict(self, x):
        parts = np.array_split(x, len(x) // 20000 + 1)
        return self.mean + np.concatenate([self.features(part) @ self.weights for part in parts])


def error(name, said, y):
    """In percent. For yes or no, how many it gets wrong. For a number, the size of the misses next
    to the size of the numbers, as in the paper."""
    if name in YES_OR_NO:
        return 100 * np.mean((said > 0) != (y > 0))
    return 100 * np.sqrt(np.mean((said - y) ** 2) / np.mean(y**2))
