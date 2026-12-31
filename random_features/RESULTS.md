# Random Features for Large-Scale Kernel Machines, rebuilt

Ali Rahimi and Benjamin Recht, NeurIPS 2007
([paper](https://proceedings.neurips.cc/paper/2007/hash/013a006f03dbc5392effeb8f18fda755-Abstract.html)).
It won the conference's Test of Time award ten years later.

Kernel machines can learn almost any curve, but they look at every pair of rows. With half a million
rows that is out of reach. *Random Features for Large-Scale Kernel Machines* found a way round. Give
each row some new columns made at random, and a plain straight-line method on those columns does
much of the same.

This notebook writes the paper's two kinds of random columns out in NumPy and SciPy, *waves* and
*grids*. It puts them against the kernels they stand in for, and against what people use today.

**What came out**

- The random columns come as close to the kernel as the theory says. A hundred times as many of them
  make the largest miss ten times smaller.
- They learn 55 to 356 times as fast as the kernel itself, on three kinds of data with 20,000 rows
  or more. On the fourth, with 7,400 rows, it is 5 times.
- They are not quite as accurate. With as many columns as in the paper, the better kind is 0.4 to
  0.6 points behind on computer use and house prices, and 2.0 to 2.4 on incomes and forests. That is
  2 to 23% of what the kernel gains over always answering the average. In the paper they are level
  or ahead, but of support vector machines, and some of those numbers come from earlier work.
- Using them on a new row is 28 to 162 times as fast on three kinds of data. On the smallest it is
  only 4 times.
- Told what grows on half a million patches of forest, waves get 13.1% of new patches wrong and
  grids 3.5%. The paper has 11.6 and 2.2%. Elsewhere it is less clear cut: grids are also better on
  computer use and house prices, where the paper has waves ahead.
- More forest keeps helping. Each doubling cuts the errors by 22 to 26%, not by up to 40.
- Today's boosted trees *(not in the paper)* do better on all four kinds of data, by 0.3 to 1.9
  points. On the forests they get 2.2% wrong.

Not tested: the paper's fifth kind of data, on attacks on a computer network, with 4.9 million rows.

Press **Run All**. The first run downloads 84 MB. The rest takes about an hour on four cores.

## Four kinds of data

<sub>**kind** python</sub>

```python
# @name Four kinds of data
# @fetch cpu_file https://huggingface.co/datasets/inria-soda/tabular-benchmark/resolve/8d0ff9103525b7e3579b180230fddb3186258301/reg_num/cpu_act.csv
# @fetch house_file https://huggingface.co/datasets/inria-soda/tabular-benchmark/resolve/8d0ff9103525b7e3579b180230fddb3186258301/reg_num/house_16H.csv
# @fetch adult_file https://huggingface.co/datasets/scikit-learn/adult-census-income/resolve/fbeef6ec0e6fd88a5028b94683144000a6b380d5/adult.csv
# @fetch forest_file https://huggingface.co/datasets/mstz/covertype/resolve/72ae206f21f416f3e7981183537e9ab071aff006/covtype.data
import numpy as np
import pandas as pd


def split(x, y, yes_no_columns, seed=0):
    """Shuffle, and keep a tenth of the rows as new ones. Columns get the same spread, or the same
    range where most of them only say yes or no."""
    order = np.random.default_rng(seed).permutation(len(x))
    known, new = np.split(order, [round(0.9 * len(x))])
    low, wide = x[known].mean(axis=0), x[known].std(axis=0)
    if yes_no_columns:
        low, wide = x[known].min(axis=0), np.ptp(x[known], axis=0)
    x = (x - low) / np.where(wide > 0, wide, 1)
    return x[known], y[known], x[new], y[new]


cpu, house, adult = (pd.read_csv(file) for file in (cpu_file, house_file, adult_file))
# The file names 52 of its 55 columns, so pandas would take the first three for an index.
forest = pd.read_csv(forest_file, header=None, skiprows=1).to_numpy(float)
people = pd.get_dummies(adult.drop(columns="income"), dtype=float)
YES_OR_NO = ("incomes", "forests")
TABLES = {
    "computer use": (cpu.drop(columns="usr"), cpu["usr"]),
    "house prices": (house.drop(columns="price"), house["price"]),
    "incomes": (people, np.where(adult["income"] == ">50K", 1, -1)),
    "forests": (forest[:, :-1], np.where(forest[:, -1] == 2, 1, -1)),
}
DATA = {
    name: split(np.asarray(x, float), np.asarray(y, float), name in YES_OR_NO)
    for name, (x, y) in TABLES.items()
}
pd.DataFrame(
    [
        {"data": name, "learned from": len(x), "new": len(new_x), "columns": x.shape[1]}
        for name, (x, _, new_x, _) in DATA.items()
    ]
)
```

**Output**

| data | learned from | new | columns |
| --- | --- | --- | --- |
| computer use | 7373 | 819 | 21 |
| house prices | 20506 | 2278 | 16 |
| incomes | 29305 | 3256 | 108 |
| forests | 522911 | 58101 | 54 |

## Trade the kernel for random columns

A kernel machine judges a new row by how close it is to every row it learned from. Closeness is a
function of two rows, the kernel, and with it a simple straight-line method can follow any curve.
But a million rows make a million million pairs. Learning needs them all, and every answer goes back
over all million rows.

The paper turns this round. Give each row a few hundred new columns, made at random, so that the
plain inner product of two rows is on average exactly their kernel. Then learn a straight line on
those columns, with the fast tools there are for that.

- **Waves.** Each column is $\sqrt{2/D}\,\cos(\omega \cdot x + b)$, with a random direction $\omega$
  and shift $b$. For normally distributed directions this gives the Gaussian kernel,
  $e^{-\gamma \lVert x-y \rVert^2}$.
- **Grids.** Lay a grid of random width and shift over the space, and give each cell a column that
  says "this row is in here". Two close rows often share a cell. With widths drawn from a gamma
  distribution this gives the Laplace kernel, $e^{-\gamma \lVert x-y \rVert_1}$.

## Two kinds of random features

<sub>**kind** python</sub>

```python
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
```

### Do they come close?

The paper proves that the largest miss shrinks like one over the square root of the number of
features. So ten times closer takes a hundred times as many.

## How close do they come to the kernel?

<sub>**kind** python</sub>

```python
# @name How close do they come to the kernel?
import matplotlib.pyplot as plt

plt.style.use("strata")
COUNTS = (10, 30, 100, 300, 1000, 3000, 10000)


def misses(repeats=5, pairs=2000):
    """The largest miss over 2,000 pairs of rows on computer use, for ever more features."""
    x = DATA["computer use"][0]
    one, two = x[:pairs], x[pairs : 2 * pairs]
    far = {Fourier: ((one - two) ** 2).sum(axis=1), Binning: np.abs(one - two).sum(axis=1)}
    out = []
    for kind, name in ((Fourier, "waves"), (Binning, "grids")):
        width = 1 / np.median(far[kind])
        for count in COUNTS:
            for seed in range(repeats):
                features = kind(x.shape[1], count, width, seed)
                if kind is Binning:
                    both = features(np.concatenate([one, two])).tocsr()
                    said = np.asarray(both[:pairs].multiply(both[pairs:]).sum(axis=1)).ravel()
                else:
                    said = (features(one) * features(two)).sum(axis=1)
                miss = np.abs(said - np.exp(-width * far[kind])).max()
                out.append({"features": name, "count": count, "largest miss": miss})
    return pd.DataFrame(out)


close = misses().groupby(["features", "count"])["largest miss"].mean().reset_index()
falls = {
    name: np.polyfit(np.log(some["count"]), np.log(some["largest miss"]), 1)[0]
    for name, some in close.groupby("features")
}


def draw_close(rows):
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for name, some in rows.groupby("features", sort=False):
        ax.loglog(some["count"], some["largest miss"], marker="o", label=name)
    ax.loglog(COUNTS, 3 / np.sqrt(COUNTS), color="0.6", ls=":", label="one over the square root")
    ax.set_xlabel("number of features")
    ax.set_ylabel("largest miss over 2,000 pairs")
    ax.set_title("More features, closer to the kernel")
    ax.legend()
    return fig


draw_close(close)
```

![cell output](results/1.png)

## Against the kernel itself

Four kinds of data, and four machines for each: the two kernels as they are, and the two kinds of
random features that stand in for them. All four are ridge regression, so nothing else differs. The
features are as many as in the paper: 300 waves or 350 grids for computer use, 500 or 30 for house
prices and incomes, 5,000 or 50 for forests.

How far closeness reaches, and how firmly the weights are held back, are chosen on rows held back
from the ones to learn from, with the same 66 settings for each machine.

## The machine with the kernel itself

<sub>**kind** python</sub>

```python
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
```

## Settings, chosen the same way for all four

<sub>**kind** python</sub>

```python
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
```

**Output**

| data | machine | width | hold | of typical |
| --- | --- | --- | --- | --- |
| computer use | exact, gaussian | 0.0045 | 0.01 | 0.1 |
| computer use | waves | 0.0014 | 0.001 | 0.03 |
| computer use | exact, laplace | 0.0071 | 0.01 | 0.1 |
| computer use | grids | 0.0214 | 0.1 | 0.3 |
| house prices | exact, gaussian | 0.0158 | 0.1 | 0.3 |
| house prices | waves | 0.0016 | 0.001 | 0.03 |
| house prices | exact, laplace | 0.0235 | 0.1 | 0.3 |
| house prices | grids | 0.0785 | 1 | 1 |
| incomes | exact, gaussian | 0.003 | 0.0001 | 0.03 |
| incomes | waves | 0.0099 | 0.0001 | 0.1 |
| incomes | exact, laplace | 0.001 | 0.0001 | 0.01 |
| incomes | grids | 0.2882 | 1 | 3 |
| forests | exact, gaussian | 7.106 | 0.1 | 30 |
| forests | waves | 0.7106 | 0.01 | 3 |
| forests | exact, laplace | 1.952 | 0.1 | 10 |
| forests | grids | 5.855 | 0.1 | 30 |

### As good, and faster?

The times are on one processor, one machine after the other. The exact machine cannot take all
523,000 patches of forest, since a table of all pairs would fill 2 TB. The paper let it run for 44
hours. Here all four get 20,000 patches, and the features get all of them further down.

For incomes and forests the error is the percent of new rows told wrong. For computer use and house
prices it is the size of the misses next to the size of the numbers, as in the paper. The file has
house prices as logarithms, where being 6% off is about a factor of two in the price.

## As good as the kernel, and how much faster?

<sub>**kind** python</sub>

```python
# @name As good as the kernel, and how much faster?
# @timeout 7200
from time import perf_counter

ROWS = 20000  # the exact machine keeps a table of all pairs, so for forests it gets this many


def one_machine(name, way, seed=0):
    x, y, new_x, new_y = DATA[name]
    if name == "forests":
        x, y = x[:ROWS], y[:ROWS]
    setting = best[name, way]
    start = perf_counter()
    learned = machine(name, way, setting["width"], setting["hold"], seed).fit(x, y)
    middle = perf_counter()
    said = learned.predict(new_x[:2000])
    end = perf_counter()
    rest = learned.predict(new_x[2000:10000])
    said = np.concatenate([said, rest])
    return {
        "data": name,
        "rows": len(x),
        "machine": way,
        "error": error(name, said, new_y[: len(said)]),
        "seconds to learn": middle - start,
        "microseconds a new row": 1e6 * (end - middle) / 2000,
    }


# One after the other and on one processor, so that the times can be compared.
with threadpool_limits(1):
    one_machine("computer use", "waves")
    runs = pd.DataFrame(
        [
            one_machine(name, way, seed)
            for name in DATA
            for way in WAYS
            for seed in range(1 if way.startswith("exact") else 5)
        ]
    )
table = runs.groupby(["data", "rows", "machine"], sort=False).mean().reset_index()
table.round({"error": 2, "seconds to learn": 2, "microseconds a new row": 1})
```

**Output**

| data | rows | machine | error | seconds to learn | microseconds a new row |
| --- | --- | --- | --- | --- | --- |
| computer use | 7373 | exact, gaussian | 3.82 | 3 | 58.3 |
| computer use | 7373 | waves | 4.83 | 0.07 | 2.4 |
| computer use | 7373 | exact, laplace | 2.63 | 4.05 | 71.2 |
| computer use | 7373 | grids | 3.04 | 0.59 | 15.2 |
| house prices | 20506 | exact, gaussian | 6.37 | 45.62 | 333.6 |
| house prices | 20506 | waves | 6.6 | 0.27 | 6.7 |
| house prices | 20506 | exact, laplace | 5.81 | 44.32 | 331.2 |
| house prices | 20506 | grids | 6.39 | 0.12 | 2 |
| incomes | 29305 | exact, gaussian | 14.77 | 122.1 | 608.6 |
| incomes | 29305 | waves | 15.91 | 0.48 | 9.6 |
| incomes | 29305 | exact, laplace | 13.45 | 171.2 | 2116 |
| incomes | 29305 | grids | 15.5 | 0.91 | 15.7 |
| forests | 20000 | exact, gaussian | 13.76 | 43.05 | 331.8 |
| forests | 20000 | waves | 16.63 | 9.93 | 121 |
| forests | 20000 | exact, laplace | 11.24 | 50.9 | 809.3 |
| forests | 20000 | grids | 13.68 | 0.78 | 11.9 |

## All the forests

Which kind of tree grows on each of 581,012 patches of Colorado, 30 by 30 metres? Told apart here is
lodgepole pine from all others, as in the paper. It has this as the case where waves do badly and
grids do well, because the answer hangs on the patches next door and not on a smooth trend.

What setting is best depends on how much there is to learn from. So it is chosen anew here, on
130,000 patches, for the waves and for the grids.

## Every forest there is

<sub>**kind** python</sub>

```python
# @name Every forest there is
# @timeout 7200
PARTS = (1, 2, 5, 10, 25, 50)
x, y, new_x, new_y = DATA["forests"]
SIZES = [len(x) // 2**halved for halved in (5, 4, 3, 2, 1)]
wide = {way: best_setting("forests", way, learn=130000, judge=20000) for way in ("waves", "grids")}


def one_forest(way, count, rows, seed=0):
    kind, setting = Fourier if way == "waves" else Binning, wide[way]
    start = perf_counter()
    learned = Quick(kind, count, setting["width"], setting["hold"], seed).fit(x[:rows], y[:rows])
    seconds = perf_counter() - start
    wrong = error("forests", learned.predict(new_x), new_y)
    return {"way": way, "count": count, "rows": rows, "error": wrong, "seconds": seconds}


asked = [("grids", count, len(x)) for count in PARTS]
asked += [("grids", 50, rows) for rows in SIZES]
with threadpool_limits(1):
    forests = [one_forest(*what) for what in asked]
with threadpool_limits(4):
    forests.append(one_forest("waves", 5000, len(x)))
forests = pd.DataFrame(forests)
forests.round({"error": 2, "seconds": 0})
```

**Output**

| way | count | rows | error | seconds |
| --- | --- | --- | --- | --- |
| grids | 1 | 522911 | 19.41 | 1 |
| grids | 2 | 522911 | 15.31 | 2 |
| grids | 5 | 522911 | 10.64 | 5 |
| grids | 10 | 522911 | 7.11 | 12 |
| grids | 25 | 522911 | 5.11 | 41 |
| grids | 50 | 522911 | 3.54 | 86 |
| grids | 50 | 16340 | 13.95 | 0 |
| grids | 50 | 32681 | 10.93 | 1 |
| grids | 50 | 65363 | 8.51 | 4 |
| grids | 50 | 130727 | 6.48 | 14 |
| grids | 50 | 261455 | 4.81 | 37 |
| waves | 5000 | 522911 | 13.1 | 157 |

## More grids, and more forest

<sub>**kind** python</sub>

```python
# @name More grids, and more forest
plt.style.use("strata")


def draw_forests(rows):
    grids = rows[rows["way"] == "grids"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    some = grids[grids["rows"] == grids["rows"].max()].sort_values("count")
    left.plot(some["count"], some["error"], marker="o")
    left.set_xlabel("number of grids")
    left.set_ylabel("new patches of forest told wrong, %")
    left.set_title("All 522,911 patches to learn from")
    some = grids[grids["count"] == 50].sort_values("rows")
    right.semilogx(some["rows"], some["error"], marker="o")
    right.set_xticks(some["rows"], [f"{rows / 1000:.0f}" for rows in some["rows"]])
    right.minorticks_off()
    right.set_xlabel("thousand patches to learn from")
    right.set_title("50 grids")
    left.set_ylim(0)
    return fig


draw_forests(forests)
```

![cell output](results/2.png)

## Against what people use today

*(Not in the paper.)* Two later rivals. The first builds its columns from rows of the data in place
of random waves, which [Yang and
others](https://papers.nips.cc/paper/2012/hash/621bf66ddb7c962aa0d22ac97d69b793-Abstract.html)
compared with the waves in 2012, and found better on some data. The second is what most people
would try first on a table now: boosted trees.

## Against what people use today

<sub>**kind** python</sub>

```python
# @name Against what people use today
# @timeout 3600
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.kernel_approximation import Nystroem


def by_trees(name):
    """Boosted trees of three sizes, each growing for as long as a tenth of the rows, held back,
    improves. The size that does best on that tenth is used."""
    x, y, new_x, new_y = DATA[name]
    kind = HistGradientBoostingClassifier if name in YES_OR_NO else HistGradientBoostingRegressor
    how = {"learning_rate": 0.2, "max_iter": 500, "early_stopping": True, "random_state": 0}
    tried = [kind(max_leaf_nodes=size, **how).fit(x, y) for size in (31, 127, 511)]
    trees = max(tried, key=lambda one: one.validation_score_.max())
    return error(name, trees.predict(new_x), new_y)


def by_known_rows(name):
    """As many features as the waves have, but made from rows of the data: how close is this row to
    each of those? Known as the Nystroem method."""
    x, y, new_x, new_y = DATA[name]
    if name == "forests":
        x, y = x[:ROWS], y[:ROWS]
    setting = best[name, "exact, gaussian"]
    close = Nystroem(gamma=setting["width"], n_components=COUNT[name][0], random_state=0)
    seen = close.fit_transform(x)
    bend = seen.T @ seen + setting["hold"] * np.eye(seen.shape[1])
    weights = cho_solve(cho_factor(bend), seen.T @ (y - y.mean()))
    return error(name, y.mean() + close.transform(new_x) @ weights, new_y)


def by_average(name):
    """One and the same answer for every new row: the average of the known ones."""
    _, y, _, new_y = DATA[name]
    return error(name, np.full(len(new_y), y.mean()), new_y)


errors = table.pivot(index="data", columns="machine", values="error").loc[list(DATA)]
ours = errors[["waves", "grids"]].min(axis=1)
ours["forests"] = forests["error"].min()
today = pd.DataFrame(
    {
        "always the average": [by_average(name) for name in DATA],
        "waves": errors["waves"],
        "as many known rows": [by_known_rows(name) for name in DATA],
        "best random features, all rows": ours,
        "boosted trees, all rows": [by_trees(name) for name in DATA],
    }
)
today.reset_index().round(2)
```

**Output**

| data | always the average | waves | as many known rows | best random features, all rows | boosted trees, all rows |
| --- | --- | --- | --- | --- | --- |
| computer use | 21.47 | 4.83 | 4.6 | 3.04 | 2.71 |
| house prices | 8.32 | 6.6 | 6.31 | 6.39 | 5.75 |
| incomes | 25 | 15.91 | 15.23 | 15.5 | 13.57 |
| forests | 48.65 | 16.63 | 14.82 | 3.54 | 2.23 |

## The paper, sentence by sentence

Each line is something the paper says, with what this notebook found. A line *holds* when it passes
a mark that was set before the results.

## What the paper says, checked

<sub>**kind** python</sub>

```python
# @name What the paper says, checked
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    if not marks:
        raise ValueError("nothing was checked")
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


def listed(values, digits=1):
    return ", ".join(f"{v:,.{digits}f}" for v in values)


FOUR = "computer use, house prices, incomes and forests"
by = table.pivot(index="data", columns="machine").loc[list(DATA)]
quick, whole = ["waves", "grids"], ["exact, gaussian", "exact, laplace"]
better = by["error"][quick].idxmin(axis=1)
behind = by["error"][quick].min(axis=1) - by["error"][whole].min(axis=1)
share = 100 * behind / (today["always the average"] - by["error"][whole].min(axis=1))


def times_faster(column):
    """How many times as fast the better of the two is as the faster exact machine."""
    ours = pd.Series({name: by.loc[name, (column, better[name])] for name in by.index})
    return by[column][whole].min(axis=1) / ours


learning, using = times_faster("seconds to learn"), times_faster("microseconds a new row")
large = by.index[table.groupby("data")["rows"].first().loc[by.index] > 10000]
all_rows = forests[forests["rows"] == forests["rows"].max()]
wrong = all_rows[all_rows["way"] == "grids"].set_index("count")["error"]
waves_wrong = all_rows[all_rows["way"] == "waves"]["error"].iloc[0]
numbers = by["error"].loc[["computer use", "house prices"]]
grown = forests[(forests["way"] == "grids") & (forests["count"] == 50)]
grown = grown.sort_values("rows")["error"].to_numpy()
cut = 100 * (1 - grown[1:] / grown[:-1])

claims = pd.DataFrame(
    [
        (
            "The more random features, the closer they come to the kernel",
            f"the largest miss falls as the count to the power {falls['waves']:.2f} for waves and "
            f"{falls['grids']:.2f} for grids; theory says -0.5",
            word(-0.6 <= fall <= -0.4 for fall in falls.values()),
        ),
        (
            "They are as accurate as the machine with the kernel itself",
            f"the better kind is behind the better kernel by {listed(behind, 2)} points on {FOUR}, "
            f"or {listed(share, 0)}% of what the kernel gains over always answering the average",
            word((behind <= 1) & (share <= 10)),
        ),
        (
            "They learn much faster",
            f"{listed(learning[large], 0)} times as fast on {', '.join(large)}; "
            f"{learning['computer use']:.0f} times on computer use, with fewer rows",
            word(learning[large] >= 10),
        ),
        (
            "They are much faster to use on a new row",
            f"{listed(using, 0)} times as fast on {FOUR}",
            word(using >= 10),
        ),
        (
            "Waves suit smooth problems, and grids suit forests",
            f"all the forests: {waves_wrong:.1f}% wrong with waves, {wrong[50]:.1f}% with grids; "
            f"computer use and house prices: {listed(numbers['waves'], 2)} with waves, "
            f"{listed(numbers['grids'], 2)} with grids",
            word([waves_wrong - wrong[50] >= 5, *(numbers["waves"] <= numbers["grids"])]),
        ),
        (
            "A modest number of grids is enough",
            f"{listed(wrong[[1, 25, 50]])}% wrong with 1, 25 and 50 grids",
            word([wrong[25] - wrong[50] < (wrong[1] - wrong[25]) / 4]),
        ),
        (
            "More forest to learn from keeps helping, by up to 40% for each doubling",
            f"each doubling cuts the errors by {listed(cut, 0)}%",
            word([*(cut > 0), cut.max() >= 35]),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
```

**Output**

| the paper says | here | verdict |
| --- | --- | --- |
| The more random features, the closer they come to the kernel | the largest miss falls as the count to the power -0.49 for waves and -0.50 for grids; theory says -0.5 | holds |
| They are as accurate as the machine with the kernel itself | the better kind is behind the better kernel by 0.41, 0.58, 2.05, 2.44 points on computer use, house prices, incomes and forests, or 2, 23, 18, 7% of what the kernel gains over always answering the average | in part |
| They learn much faster | 356, 134, 55 times as fast on house prices, incomes, forests; 5 times on computer use, with fewer rows | holds |
| They are much faster to use on a new row | 4, 162, 39, 28 times as fast on computer use, house prices, incomes and forests | in part |
| Waves suit smooth problems, and grids suit forests | all the forests: 13.1% wrong with waves, 3.5% with grids; computer use and house prices: 4.83, 6.60 with waves, 3.04, 6.39 with grids | in part |
| A modest number of grids is enough | 19.4, 5.1, 3.5% wrong with 1, 25 and 50 grids | holds |
| More forest to learn from keeps helping, by up to 40% for each doubling | each doubling cuts the errors by 22, 22, 24, 26, 26% | in part |

## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. Two marks were made
stricter later, and none easier.
What differs from the paper, and what was settled later:

- **The exact machine** is ridge regression with the kernel, so that it differs from the random
  features in nothing else. The paper's are support vector machines, and some of their numbers come
  from earlier work. "The kernel itself" is the better of two kernels here, and for times the faster
  one.
- **The forests** have more rows than an exact machine can take here. Accuracy and speed are
  compared on 20,000 patches, and the random features get all 522,911 after that.
- **House prices** stand in for the paper's census data with 119 columns, which was not to be had.
  They come from the same census, with 16 columns.
- **The settings** to choose from were 21 at first, and are 66 now, for all four machines alike.
  They are chosen on 8,000 rows, not 2,000. On incomes three of the machines still take the least
  firm hold there is, so they might do a little better.
- **The two stricter marks** came after a code review of the first version. To be as accurate, the
  random features must also keep nine tenths of what the kernel gains over always answering the
  average, since a point is a lot for house prices. And one doubling of the forest must cut the
  errors by 35%, not 25, since the paper says up to 40.
- **The boosted trees** had one size at first, and lost on the forests. Now the best of three sizes
  is chosen on a tenth of the rows held back, and they win there too.
- **The setting for all the forests** was chosen on 50,000 patches in the first full run. There
  three of the four holds do equally well, and it took the least firm one, which is worse on all the
  patches. With it, grids got 4.8% wrong, 25 of them did much worse than 50, and *a modest number of
  grids is enough* did not hold. The setting is now chosen on 130,000 patches. That is a repair made
  after seeing a result, so it is told here.

A cell that says *not tested* is one that this notebook cannot answer.

## The main claims, tested

<sub>**kind** python</sub>

```python
# @name The main claims, tested
NOTHING = ("", "not tested")
WHERE = (
    "sections 3 and 4",
    "abstract; section 5; its table 1",
    "abstract; section 5; its table 1",
    "section 1",
    "section 5; its table 1",
    "section 5; its figure 3",
    "section 5; its figure 3",
)
lost = today["best random features, all rows"] - today["boosted trees, all rows"]
BEYOND = {
    1: (
        f"behind today's boosted trees by {listed(lost, 2)} points on {FOUR}",
        word(lost <= 1),
    )
}
main_claims = pd.DataFrame(
    [
        (says, where, here, there, *BEYOND.get(n, NOTHING))
        for n, ((says, here, there), where) in enumerate(
            zip(claims.itertuples(index=False), WHERE, strict=True)
        )
    ],
    columns=["main claim", "where", "on its own setup", "there", "beyond it", "beyond"],
)
main_claims
```

**Output**

| main claim | where | on its own setup | there | beyond it | beyond |
| --- | --- | --- | --- | --- | --- |
| The more random features, the closer they come to the kernel | sections 3 and 4 | the largest miss falls as the count to the power -0.49 for waves and -0.50 for grids; theory says -0.5 | holds |  | not tested |
| They are as accurate as the machine with the kernel itself | abstract; section 5; its table 1 | the better kind is behind the better kernel by 0.41, 0.58, 2.05, 2.44 points on computer use, house prices, incomes and forests, or 2, 23, 18, 7% of what the kernel gains over always answering the average | in part | behind today's boosted trees by 0.33, 0.64, 1.92, 1.31 points on computer use, house prices, incomes and forests | in part |
| They learn much faster | abstract; section 5; its table 1 | 356, 134, 55 times as fast on house prices, incomes, forests; 5 times on computer use, with fewer rows | holds |  | not tested |
| They are much faster to use on a new row | section 1 | 4, 162, 39, 28 times as fast on computer use, house prices, incomes and forests | in part |  | not tested |
| Waves suit smooth problems, and grids suit forests | section 5; its table 1 | all the forests: 13.1% wrong with waves, 3.5% with grids; computer use and house prices: 4.83, 6.60 with waves, 3.04, 6.39 with grids | in part |  | not tested |
| A modest number of grids is enough | section 5; its figure 3 | 19.4, 5.1, 3.5% wrong with 1, 25 and 50 grids | holds |  | not tested |
| More forest to learn from keeps helping, by up to 40% for each doubling | section 5; its figure 3 | each doubling cuts the errors by 22, 22, 24, 26, 26% | in part |  | not tested |

## Use it

- **Your own data.** `Quick(Fourier, count, width, hold).fit(x, y).predict(new_x)` takes numbers in
  columns. `best_setting` shows how to choose the width and the hold. Put columns on the same scale
  first.
- **Which kind?** Try grids where near neighbours tell most, and waves where the answer changes
  smoothly.
- **Ready made.** scikit-learn has the waves as `RBFSampler`, and columns made from known rows as
  `Nystroem`.
- **Cite the paper** for the idea: Rahimi and Recht, *Random Features for Large-Scale Kernel
  Machines*, NeurIPS 2007. Cite this notebook for the check.

*Data: the computer activity table of [Delve](https://www.cs.toronto.edu/~delve/data/datasets.html),
1990 census house prices from the same place, [Adult](https://doi.org/10.24432/C5XW20) of Becker and
Kohavi, and [Covertype](https://doi.org/10.24432/C50K5N) of Blackard (both CC BY 4.0), from copies
on Hugging Face.*
