# @name Settings, chosen the same way for all four
# @timeout 3600
from concurrent.futures import ThreadPoolExecutor
from itertools import product

from scipy.linalg import LinAlgError
from threadpoolctl import threadpool_limits

# As many features as in the paper's table 1: waves, then grids.
COUNT = {
    "computer use": (300, 350),
    "house prices": (500, 30),
    "incomes": (500, 30),
    "forests": (5000, 50),
}
WAYS = ("exact, gaussian", "waves", "exact, laplace", "grids")
WIDTHS = (0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100)
HOLDS = (0.001, 0.01, 0.1, 1)


def machine(name, way, width, hold, seed=0):
    if way.startswith("exact"):
        return Exact(way.split()[-1], width, hold)
    waves, grids = COUNT[name]
    kind, count = (Fourier, waves) if way == "waves" else (Binning, grids)
    return Quick(kind, count, width, hold, seed)


def typical(x, way):
    """How far apart two rows usually are, in the kernel's own measure. Widths are parts of it."""
    off = x[:1000] - x[1000:2000]
    squared = way in ("exact, gaussian", "waves")
    return np.median((off**2 if squared else np.abs(off)).sum(axis=1))


def best_setting(name, way, learn=4000, judge=2000):
    """Learn from some rows with each setting, and keep the one that does best on some others. The
    new rows play no part."""
    x, y, *_ = DATA[name]
    known, held = slice(learn), slice(learn, learn + judge)

    def score(setting):
        width, hold = setting[0] / typical(x, way), setting[1]
        try:
            learned = machine(name, way, width, hold).fit(x[known], y[known])
        except LinAlgError:  # held back so little that rounding decides
            return np.inf
        return error(name, learned.predict(x[held]), y[held])

    settings = list(product(WIDTHS, HOLDS))
    with threadpool_limits(1), ThreadPoolExecutor(4) as pool:
        scores = list(pool.map(score, settings))
    width, hold = settings[int(np.argmin(scores))]
    return {"width": width / typical(x, way), "hold": hold, "of typical": width}


best = {(name, way): best_setting(name, way) for name in DATA for way in WAYS}
pd.DataFrame([{"data": n, "machine": w} | setting for (n, w), setting in best.items()]).round(4)
