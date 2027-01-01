# @name A learning rate and first weights for each
# @timeout 3600
from concurrent.futures import ThreadPoolExecutor

# The paper's network for digits: three layers of 100 sigmoids, then the ten answers.
LAYERS = ((784, 100), (100, 100), (100, 100), (100, 10))
RATES = (0.3, 1.0, 3.0, 10.0)
WIDTHS = (0.001, 0.01, 0.1, 1.0, "fitted")


def side_by_side(job, jobs):
    """Four networks at a time, one on each core."""
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(lambda one: job(*one), jobs))


def ends_at(normed, size, rate):
    """Right answers on digits held back, after half as many steps as the paper takes."""
    *_, (_, net) = learn(start(0, LAYERS, size, normed), 0, digits, 25000, rate, looks=1)
    return normed, size, rate, percent_right(net, digits, "choose")


tried = pd.DataFrame(
    side_by_side(ends_at, [(n, s, r) for n in (False, True) for s in WIDTHS for r in RATES]),
    columns=["normalized", "first weights", "rate", "right"],
)
best = {n: some.loc[some["right"].idxmax()] for n, some in tried.groupby("normalized")}
tried.pivot(index=["normalized", "first weights"], columns="rate", values="right").loc[
    [(n, s) for n in (False, True) for s in WIDTHS]
].round(2).reset_index()
