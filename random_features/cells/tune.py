# @name Settings, chosen the same way for all four
# @timeout 3600
from concurrent.futures import ThreadPoolExecutor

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
WIDTHS = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100)
HOLDS = (0.0001, 0.001, 0.01, 0.1, 1, 10)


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


def best_setting(name, way, learn=8000, judge=2500):
    """Learn from some rows with each setting, and keep the one that does best on some others. The
    new rows play no part."""
    x, y, *_ = DATA[name]
    learn = min(learn, len(x) - judge)
    known, held = slice(learn), slice(learn, learn + judge)

    def scores(part):
        learner, out = machine(name, way, part / typical(x, way), None), []
        prepared = learner.prepare(x[known], y[known])
        for hold in HOLDS:
            learner.hold = hold
            try:
                said = learner.fit(x[known], y[known], prepared).predict(x[held])
            except LinAlgError:  # held back so little that rounding decides
                out.append(np.inf)
            else:
                out.append(error(name, said, y[held]))
        return out

    with threadpool_limits(1), ThreadPoolExecutor(3) as pool:
        table = np.array(list(pool.map(scores, WIDTHS)))
    part, hold = np.unravel_index(table.argmin(), table.shape)
    width = WIDTHS[part] / typical(x, way)
    return {"width": width, "hold": HOLDS[hold], "of typical": WIDTHS[part]}


best = {(name, way): best_setting(name, way) for name in DATA for way in WAYS}
pd.DataFrame([{"data": n, "machine": w} | setting for (n, w), setting in best.items()]).round(4)
