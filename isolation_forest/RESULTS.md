# Isolation Forest, rebuilt

Fei Tony Liu, Kai Ming Ting and Zhi-Hua Zhou, ICDM 2008
([paper](https://doi.org/10.1109/ICDM.2008.17)).

How do you find the odd rows in a table when nobody has marked any? Most methods learn what is
ordinary and look for what is far from it. *Isolation Forest* turns that round. Cut the table at
random, again and again, until every row is alone. A row that is alone after few cuts is odd. It is
in most libraries today, and often the first thing tried.

This notebook writes the forest in a few lines, runs the paper's tests on ten of its twelve tables,
and then asks what the paper did not: does it hold on 29 other tables, and can you use what it
finds?

**What came out**

- The paper's numbers come back almost to the digit. On Http the area under the curve is 1.00, on
  ForestCover 0.88, on Shuttle 1.00, as in the paper.
- It is ahead of a search for near neighbors on all seven tables of over 1,000 rows, if only just on
  one. On 29 other tables it is ahead on 16, so there the choice is close to even.
- Adding up how rare a row is in each column, with no trees at all, is only 0.01 behind it on
  average on those 29.
- Small samples are fast, and mostly not better. The paper says that anomalies hide in a crowd when
  a tree sees all rows. In made data they do, if the crowd is tight. On 32 real tables 256 rows a
  tree are better on 5, and all rows are better on 11.
- It takes 500 columns of flat noise well, if each tree picks its columns as the paper says. If the
  noise has long tails, as amounts of money do, that picks the noise.
- **A high score is not a useful list.** On ForestCover, with 0.88, the first 100 rows it lists have
  6 anomalies in them. On Smtp, with 0.91, they have none.

Press **Run All**. The first run downloads 15 MB. The rest takes about ten minutes on four cores.

## Read the paper's tables

<sub>**kind** python</sub>

```python
# @name Read the paper's tables
# @fetch http https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/16_http.npz
# @fetch cover https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/10_cover.npz
# @fetch smtp https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/34_smtp.npz
# @fetch shuttle https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/32_shuttle.npz
# @fetch mammography https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/23_mammography.npz
# @fetch annthyroid https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/2_annthyroid.npz
# @fetch satellite https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/30_satellite.npz
# @fetch pima https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/29_Pima.npz
# @fetch breastw https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/4_breastw.npz
# @fetch ionosphere https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/18_Ionosphere.npz
import numpy as np
import pandas as pd


def read(path):
    """The columns of a table, and which rows are anomalies."""
    with np.load(path) as kept:
        return kept["X"].astype("f8"), kept["y"] == 1


tables = {
    "Http": read(http),
    "ForestCover": read(cover),
    "Smtp": read(smtp),
    "Shuttle": read(shuttle),
    "Mammography": read(mammography),
    "Annthyroid": read(annthyroid),
    "Satellite": read(satellite),
    "Pima": read(pima),
    "Breastw": read(breastw),
    "Ionosphere": read(ionosphere),
}


def described(tables):
    return pd.DataFrame(
        [
            {"table": name, "rows": len(x), "columns": x.shape[1], "anomalies, %": 100 * odd.mean()}
            for name, (x, odd) in tables.items()
        ]
    )


described(tables).round(2)
```

**Output**

| table | rows | columns | anomalies, % |
| --- | --- | --- | --- |
| Http | 567498 | 3 | 0.39 |
| ForestCover | 286048 | 10 | 0.96 |
| Smtp | 95156 | 3 | 0.03 |
| Shuttle | 49097 | 9 | 7.15 |
| Mammography | 11183 | 6 | 2.32 |
| Annthyroid | 7200 | 6 | 7.42 |
| Satellite | 6435 | 36 | 31.64 |
| Pima | 768 | 8 | 34.9 |
| Breastw | 683 | 9 | 34.99 |
| Ionosphere | 351 | 32 | 35.9 |

## The forest

A tree takes 256 rows, picks a column at random and cuts it at a random place between its smallest
and largest value. Each side is cut again, until every row is alone or the tree is eight cuts deep.
A hundred such trees are a forest, and a row's score comes from how many cuts it takes on average to
reach it: near 1 for few, about 0.5 if it is like all the others.

## A forest that cuts at random

<sub>**kind** python</sub>

```python
# @name A forest that cuts at random
from scipy.stats import rankdata

ROWS, TREES = 256, 100


def depth_left(count):
    """The cuts it takes on average to tell apart this many rows: c(n) in the paper."""
    count = np.asarray(count, float)
    harmonic = np.log(np.maximum(count - 1, 1)) + 0.5772156649
    return np.where(
        count > 2, 2 * harmonic - 2 * (count - 1) / np.maximum(count, 1), np.where(count == 2, 1, 0)
    )


def grow(sample, draw, columns=None):
    """One tree. Pick a column at random, cut it at random between its smallest and largest value,
    and do the same on both sides, until every row is alone or the tree is as deep as a balanced
    one would be. Places 2i + 1 and 2i + 2 are the two sides of place i; at the bottom is how many
    cuts it took to get there."""
    height = int(np.ceil(np.log2(len(sample))))
    column = np.zeros(2**height - 1, int)
    cut = np.full(2**height - 1, np.inf)  # Where nothing was cut, every row goes the same way.
    cuts = np.zeros(2**height)
    todo = [(0, 0, np.arange(len(sample)))]
    while todo:
        place, depth, rows = todo.pop()
        low, high = sample[rows].min(axis=0), sample[rows].max(axis=0)
        varied = np.flatnonzero(high > low)
        if columns is not None:
            varied = np.intersect1d(varied, columns)
        if depth == height or len(rows) == 1 or not len(varied):
            first = (place + 1) * 2 ** (height - depth) - 2**height
            cuts[first] = depth + depth_left(len(rows))
            continue
        chosen = draw.choice(varied)
        column[place] = chosen
        # Above the smallest value, or no row would be left on the other side.
        above = np.nextafter(low[chosen], high[chosen])
        cut[place] = max(draw.uniform(low[chosen], high[chosen]), above)
        right = sample[rows, chosen] >= cut[place]
        todo += [
            (2 * place + 1, depth + 1, rows[~right]),
            (2 * place + 2, depth + 1, rows[right]),
        ]
    return column, cut, cuts


def cuts_needed(tree, table):
    """How many cuts it takes to get each row alone."""
    column, cut, cuts = tree
    place, rows = np.zeros(len(table), int), np.arange(len(table))
    while (len(cuts) - 1) > place[0]:
        place = 2 * place + 1 + (table[rows, column[place]] >= cut[place])
    return cuts[place - len(cuts) + 1]


def isolation(table, seed, learn_from=None, rows=ROWS, trees=TREES, pick=None):
    """The paper's score for every row: near 1 if it takes few cuts to get it alone, 0.5 if as many
    as for any other. *learn_from* is what the trees are grown on, if not on the table itself, and
    *pick* says which columns a tree may use, given its sample."""
    learn_from = table if learn_from is None else learn_from
    if not (np.isfinite(table).all() and np.isfinite(learn_from).all()):
        raise ValueError("fill in or drop missing values first: a tree cannot cut them")
    draw = np.random.default_rng(seed)
    rows, total = min(rows, len(learn_from)), np.zeros(len(table))
    for _ in range(trees):
        sample = learn_from[draw.choice(len(learn_from), rows, replace=False)]
        total += cuts_needed(grow(sample, draw, pick and pick(sample)), table)
    return 2 ** (-total / trees / depth_left(rows))


def auc(score, odd):
    """The chance that an anomaly scores higher than an ordinary row; ties count as half."""
    rank = rankdata(score)
    return float((rank[odd].mean() - (odd.sum() + 1) / 2) / (~odd).sum())
```

## What it is compared with

The paper's three rivals, and one more. *Distance* is the average distance to the five nearest rows,
which is what the paper's ORCA looks for, here worked out exactly. *LOF* asks how much emptier it is
around a row than around its neighbors. The *random forest* learns to tell the table from rows made
up at random. *Histograms* are not in the paper: how rare is a row's value in each column alone,
added up
([Goldstein and Dengel, 2012](https://dfki.de/fileadmin/user_upload/import/6431_HBOS-KI-2012.pdf)).

Below, the area under the curve: the chance that an anomaly scores higher than an ordinary row. 1 is
perfect, 0.5 is guessing. As in the paper, LOF sits out the largest tables, and the random forest
all but the smallest. LOF is thrown off by equal rows, and its library warns of that on some of the
tables, so its scores may be lower than it deserves.

## The methods it is compared with

<sub>**kind** python</sub>

```python
# @name The methods it is compared with
import os

from joblib import Parallel, delayed, parallel_config
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors


def same_spread(table):
    """Every column with average 0 and standard deviation 1, so that none counts for more."""
    spread = table.std(axis=0)
    return (table - table.mean(axis=0)) / np.where(spread > 0, spread, 1)


def distance(table, near=5, jobs=-1, search="auto"):
    """The average distance to the five nearest other rows, as ORCA has it."""
    model = NearestNeighbors(n_neighbors=near, n_jobs=jobs, algorithm=search)
    return model.fit(same_spread(table)).kneighbors()[0].mean(axis=1)


def density(table):
    """LOF: how much emptier it is around a row than around its ten nearest neighbors."""
    model = LocalOutlierFactor(n_neighbors=10, n_jobs=-1).fit(same_spread(table))
    return -model.negative_outlier_factor_


def random_forest(table, seed=0):
    """A forest that learns to tell the table from rows made up at random. An anomaly seldom ends up
    in the same leaf as other rows."""
    draw = np.random.default_rng(seed)
    made_up = draw.uniform(table.min(axis=0), table.max(axis=0), table.shape)
    model = RandomForestClassifier(100, random_state=seed)
    model.fit(np.vstack([table, made_up]), np.repeat([1, 0], len(table)))
    leaves = model.apply(table)
    together = (leaves[:, None] == leaves[None]).mean(axis=2)
    return 1 / (together**2).sum(axis=1)


def histograms(table, bins=10):
    """No trees and no distances: how rare a row's value is in each column alone, added up."""
    score = np.zeros(len(table))
    for column in table.T:
        count, edges = np.histogram(column, bins)
        score -= np.log(count[np.clip(np.digitize(column, edges[1:-1]), 0, bins - 1)] / len(table))
    return score


def library(table, seed, learn_from=None, rows=ROWS, trees=TREES):
    """scikit-learn's version of the forest above, faster where a tree has many rows."""
    learn_from = table if learn_from is None else learn_from
    model = IsolationForest(n_estimators=trees, max_samples=min(rows, len(learn_from)))
    return -model.set_params(random_state=seed).fit(learn_from).score_samples(table)


def side_by_side(function, jobs):
    """Run the jobs on every core, one thread each."""
    with parallel_config(backend="loky", inner_max_num_threads=1):
        return Parallel(n_jobs=os.cpu_count())(delayed(function)(*job) for job in jobs)


SEEDS = range(10)


def forest_auc(table, odd, seed, method=isolation, **options):
    return auc(method(table, seed, **options), odd)
```

## The same as scikit-learn's?

<sub>**kind** python</sub>

```python
# @name The same as scikit-learn's?
def both(table, odd, seed):
    return isolation(table, seed), library(table, seed)


check = side_by_side(both, [(*tables["Annthyroid"], seed) for seed in SEEDS])
mine, theirs = (np.mean([pair[i] for pair in check], axis=0) for i in range(2))
pd.DataFrame(
    {
        "Annthyroid, ten forests": ["written above", "scikit-learn"],
        "average score": [mine.mean(), theirs.mean()],
        "AUC": [auc(mine, tables["Annthyroid"][1]), auc(theirs, tables["Annthyroid"][1])],
        "agreement of the scores": [np.corrcoef(mine, theirs)[0, 1]] * 2,
    }
).round(3)
```

**Output**

| Annthyroid, ten forests | average score | AUC | agreement of the scores |
| --- | --- | --- | --- |
| written above | 0.412 | 0.823 | 0.999 |
| scikit-learn | 0.412 | 0.821 | 0.999 |

## All of them on the paper's tables

<sub>**kind** python</sub>

```python
# @name All of them on the paper's tables
def compare(tables, methods):
    """The area under the curve of every method on every table: the average of ten forests, and
    the others once, since they have no luck in them."""
    jobs = [(x, odd, seed) for x, odd in tables.values() for seed in SEEDS]
    ours = np.reshape(side_by_side(forest_auc, jobs), (len(tables), len(SEEDS)))
    rows = []
    for (name, (x, odd)), forests in zip(tables.items(), ours, strict=True):
        row = {"table": name, "rows": len(x), "isolation forest": forests.mean()}
        row["give or take"] = forests.std(ddof=1)
        for title, (method, most_rows) in methods.items():
            row[title] = auc(method(x), odd) if len(x) <= most_rows else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("table")


compared = compare(
    tables,
    {
        "distance": (distance, np.inf),
        "LOF": (density, 100_000),
        "random forest": (random_forest, 1_000),
        "histograms": (histograms, np.inf),
    },
)
compared.round(3).reset_index()
```

**Output**

| table | rows | isolation forest | give or take | distance | LOF | random forest | histograms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Http | 567498 | 1 | 0.001 | 0.231 |  |  | 0.993 |
| ForestCover | 286048 | 0.88 | 0.029 | 0.776 |  |  | 0.849 |
| Smtp | 95156 | 0.906 | 0.007 | 0.882 | 0.383 |  | 0.814 |
| Shuttle | 49097 | 0.997 | 0.001 | 0.631 | 0.516 |  | 0.985 |
| Mammography | 11183 | 0.864 | 0.007 | 0.833 | 0.671 |  | 0.853 |
| Annthyroid | 7200 | 0.82 | 0.017 | 0.819 | 0.709 |  | 0.618 |
| Satellite | 6435 | 0.698 | 0.009 | 0.657 | 0.525 |  | 0.75 |
| Pima | 768 | 0.667 | 0.01 | 0.711 | 0.575 | 0.661 | 0.69 |
| Breastw | 683 | 0.985 | 0.002 | 0.977 | 0.466 | 0.972 | 0.985 |
| Ionosphere | 351 | 0.849 | 0.007 | 0.927 | 0.895 | 0.879 | 0.524 |

```text title="stderr"
/home/user/papers/isolation_forest/.venv/lib/python3.14/site-packages/sklearn/neighbors/_lof.py:315: UserWarning: Duplicate values are leading to incorrect results. Increase the number of neighbors for more accurate results.
  warnings.warn(
/home/user/papers/isolation_forest/.venv/lib/python3.14/site-packages/sklearn/neighbors/_lof.py:315: UserWarning: Duplicate values are leading to incorrect results. Increase the number of neighbors for more accurate results.
  warnings.warn(
/home/user/papers/isolation_forest/.venv/lib/python3.14/site-packages/sklearn/neighbors/_lof.py:315: UserWarning: Duplicate values are leading to incorrect results. Increase the number of neighbors for more accurate results.
  warnings.warn(
```

## How long it takes

The forest never compares two rows, so its time grows with the rows and not with their pairs. All on
one core, and for the pairs measured on 200 rows and scaled up. The k-d tree *(not in the paper)* is
how libraries look for neighbors now. It and the second forest are scikit-learn's.

## How long they take, on one core

<sub>**kind** python</sub>

```python
# @name How long they take, on one core
import time

from scipy.spatial.distance import cdist


def seconds(work, times=3):
    """The shortest of a few tries."""
    taken = []
    for _ in range(times):
        start = time.perf_counter()
        work()
        taken.append(time.perf_counter() - start)
    return min(taken)


def every_pair(table, asked=200):
    """Compare each row with every other. The time is measured for some rows and scaled up."""
    x = same_spread(table)
    some = x[np.random.default_rng(0).choice(len(x), asked, replace=False)]

    def work():
        for part in np.array_split(some, 4):
            np.partition(cdist(part, x), 5, axis=1)[:, :6].mean(axis=1)

    return seconds(work) * len(x) / asked


http = tables["Http"][0]
mixed = http[np.random.default_rng(0).permutation(len(http))]
growth = pd.DataFrame(
    [
        {"rows": rows, "seconds": seconds(lambda part=mixed[:rows]: isolation(part, 0))}
        for rows in (len(http) // 8, len(http) // 4, len(http) // 2, len(http))
    ]
)
power = np.polyfit(np.log(growth["rows"]), np.log(growth["seconds"]), 1)[0]

large = [name for name, (x, _) in tables.items() if len(x) > 1_000]
timed = pd.DataFrame(
    [
        {
            "table": name,
            "rows": len(tables[name][0]),
            "isolation forest, s": seconds(lambda x=tables[name][0]: isolation(x, 0)),
            "scikit-learn's, s": seconds(lambda x=tables[name][0]: library(x, 0)),
            "every pair of rows, s": every_pair(tables[name][0]),
            "k-d tree, s": seconds(lambda x=tables[name][0]: distance(x, jobs=1, search="kd_tree")),
        }
        for name in large
    ]
).set_index("table")
timed.round(2).reset_index()
```

**Output**

| table | rows | isolation forest, s | scikit-learn's, s | every pair of rows, s | k-d tree, s |
| --- | --- | --- | --- | --- | --- |
| Http | 567498 | 5.63 | 2.66 | 2696 | 4.83 |
| ForestCover | 286048 | 2.77 | 1.05 | 868.4 | 5.01 |
| Smtp | 95156 | 0.84 | 0.53 | 69.75 | 0.36 |
| Shuttle | 49097 | 0.48 | 0.35 | 18.48 | 2.85 |
| Mammography | 11183 | 0.25 | 0.15 | 0.79 | 0.11 |
| Annthyroid | 7200 | 0.21 | 0.12 | 0.32 | 0.05 |
| Satellite | 6435 | 0.31 | 0.13 | 0.77 | 0.25 |

## How little it needs

The paper's most surprising claim: a tree needs only a few hundred rows, however large the table.

## How many rows a tree, and how many trees

<sub>**kind** python</sub>

```python
# @name How many rows a tree, and how many trees
SIZES = [2**power for power in range(1, 16)]
FORESTS = [1, 2, 5, 10, 20, 50, 100, 200, 500]


def fewer_to_score(table, odd, ordinary=50_000):
    """All anomalies and some of the other rows: the area under the curve needs no more."""
    draw = np.random.default_rng(0)
    others = np.flatnonzero(~odd)
    chosen = draw.choice(others, min(ordinary, len(others)), replace=False)
    kept = np.concatenate([np.flatnonzero(odd), chosen])
    return table[kept], odd[kept]


def at_size(name, seed, rows, trees):
    x, odd = tables[name]
    seen, seen_odd = fewer_to_score(x, odd)
    return auc(library(seen, seed, x, rows, trees), seen_odd)


def swept(names, sizes, forests):
    jobs = [(n, s, r, t) for n in names for r in sizes for t in forests for s in SEEDS]
    found = pd.DataFrame(jobs, columns=["table", "seed", "rows a tree", "trees"])
    found["AUC"] = side_by_side(at_size, jobs)
    return found.groupby(["table", "rows a tree", "trees"])["AUC"].mean()


by_rows = swept(["Http", "ForestCover"], SIZES, [TREES]).droplevel("trees").unstack("table")
by_trees = swept(["Satellite", "ForestCover"], [ROWS], FORESTS).droplevel("rows a tree")
by_trees = by_trees.unstack("table")
by_rows.round(3).reset_index()
```

**Output**

| rows a tree | ForestCover | Http |
| --- | --- | --- |
| 2 | 0.5 | 0.5 |
| 4 | 0.718 | 0.901 |
| 8 | 0.746 | 0.946 |
| 16 | 0.777 | 0.965 |
| 32 | 0.808 | 0.984 |
| 64 | 0.828 | 0.994 |
| 128 | 0.861 | 0.999 |
| 256 | 0.879 | 1 |
| 512 | 0.894 | 0.999 |
| 1024 | 0.897 | 0.998 |
| 2048 | 0.916 | 0.997 |
| 4096 | 0.92 | 0.995 |
| 8192 | 0.923 | 0.994 |
| 16384 | 0.924 | 0.993 |
| 32768 | 0.928 | 0.992 |

## Small samples and few trees are enough

<sub>**kind** python</sub>

```python
# @name Small samples and few trees are enough
import matplotlib.pyplot as plt

plt.style.use("strata")
fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), sharey=True)
for ax, table, usual, label in (
    (axes[0], by_rows, ROWS, "rows a tree"),
    (axes[1], by_trees, TREES, "trees"),
):
    for name in table.columns:
        ax.plot(table.index, table[name], marker="o", ms=4, label=name)
    ax.axvline(usual, color="0.6", lw=1, ls="--")
    ax.set_xscale("log", base=2 if table is by_rows else 10)
    ax.set_xlabel(f"{label} (dashed: the usual {usual})")
    ax.legend(loc="lower right" if table is by_rows else "lower left")
axes[0].set_ylabel("area under the curve")
fig.tight_layout()
fig
```

![cell output](results/1.png)

## When anomalies hide in a crowd

Why should a tree see so few rows? The paper says that with all of them, many anomalies close
together look like a small ordinary group, and that a sample thins them out. It shows this on made
data, but not all of its settings. So here is a cloud of ordinary rows with two crowds of anomalies,
as wide as the cloud or tighter, at the distance where 128 rows a tree do as well as in the paper.

## A crowd of anomalies

<sub>**kind** python</sub>

```python
# @name A crowd of anomalies
PAPER = {"128 rows a tree": 0.91, "all rows": 0.67}
WIDTHS = [0.1, 0.3, 1.0]
DISTANCES = np.arange(1.0, 6.01, 0.25)


def two_crowds(seed, distance_away, width, rows=4096):
    """After Mulcross: a cloud of ordinary rows in four columns, and a tenth of the rows in two
    crowds, one on each side of it."""
    draw = np.random.default_rng(seed)
    odd = np.arange(rows) < rows // 10
    table = draw.normal(size=(rows, 4))
    side = np.where(np.arange(rows) % 2, 1, -1)[:, None] / 2
    table[odd] = (table * width + side * distance_away)[odd]
    return table, odd


def crowd_auc(width, distance_away, rows, seed):
    table, odd = two_crowds(seed, distance_away, width)
    return auc(library(table, seed, rows=rows), odd)


jobs = [(w, d, r, s) for w in WIDTHS for d in DISTANCES for r in (128, 4096) for s in SEEDS]
crowds = pd.DataFrame(jobs, columns=["width of a crowd", "distance", "rows a tree", "seed"])
crowds["AUC"] = side_by_side(crowd_auc, jobs)
crowds = crowds.groupby(["width of a crowd", "distance", "rows a tree"])["AUC"].mean().unstack()
crowds.columns = list(PAPER)

# The distance at which 128 rows a tree do as well as in the paper, for each width.
off = (crowds["128 rows a tree"] - PAPER["128 rows a tree"]).abs()
crowded = crowds.loc[off.groupby("width of a crowd").idxmin()]
crowded.round(3).reset_index()
```

**Output**

| width of a crowd | distance | 128 rows a tree | all rows |
| --- | --- | --- | --- |
| 0.1 | 3.75 | 0.913 | 0.571 |
| 0.3 | 3.5 | 0.928 | 0.781 |
| 1 | 3 | 0.904 | 0.887 |

## Columns that mean nothing

Add 506 columns of noise to a table of six, and a tree that cuts columns at random mostly cuts
noise. The paper lets each tree use only the columns with the highest *kurtosis*: the ones where a
few values lie far out.

The noise in the paper is flat. The rows with *long tails* are not in the paper: there the noise too
has values far out, as incomes and file sizes do.

## Five hundred columns of noise

<sub>**kind** python</sub>

```python
# @name Five hundred columns of noise
from scipy.stats import kurtosis

NOISE = {
    "none": None,
    "flat": lambda draw, shape: draw.uniform(size=shape),
    "long tails": lambda draw, shape: draw.lognormal(size=shape),
}


def steepest(columns):
    """Let a tree use only the columns of its sample with the highest kurtosis: the ones with a few
    values far out."""

    def pick(sample):
        steep = np.nan_to_num(kurtosis(sample, axis=0), nan=-np.inf)
        return np.argsort(-steep)[:columns]

    return pick


def with_noise(name, kind, seed):
    x, odd = tables[name]
    draw = np.random.default_rng(seed)
    if NOISE[kind] is None:
        return {"table": name, "noise": kind, "isolation forest": auc(isolation(x, seed), odd)}
    wide = np.hstack([x, NOISE[kind](draw, (len(x), 506))])
    return {
        "table": name,
        "noise": kind,
        "isolation forest": auc(isolation(wide, seed), odd),
        "... picking columns": auc(isolation(wide, seed, pick=steepest(x.shape[1])), odd),
        "distance": auc(distance(wide, jobs=1), odd) if seed < 3 else np.nan,
    }


noisy = pd.DataFrame(
    side_by_side(
        with_noise,
        [
            (name, kind, s)
            for name in ("Mammography", "Annthyroid")
            for kind in NOISE
            for s in SEEDS
        ],
    )
)
noisy = noisy.groupby(["table", "noise"], sort=False).mean()
for name in ("Mammography", "Annthyroid"):
    noisy.loc[(name, "none"), "distance"] = compared.loc[name, "distance"]
noisy.round(3).reset_index()
```

**Output**

| table | noise | isolation forest | ... picking columns | distance |
| --- | --- | --- | --- | --- |
| Mammography | none | 0.864 |  | 0.833 |
| Mammography | flat | 0.536 | 0.847 | 0.69 |
| Mammography | long tails | 0.546 | 0.51 | 0.548 |
| Annthyroid | none | 0.82 |  | 0.819 |
| Annthyroid | flat | 0.53 | 0.829 | 0.571 |
| Annthyroid | long tails | 0.527 | 0.741 | 0.525 |

## Without a single anomaly to learn from

Half of each table to learn from, with its anomalies or without them, and the other half to score.
The paper has the first two tables.

## Learning from ordinary rows alone

<sub>**kind** python</sub>

```python
# @name Learning from ordinary rows alone
def taught(name, seed):
    """Half of the table to learn from, with its anomalies or without them, half to score."""
    x, odd = tables[name]
    half = np.random.default_rng(seed).random(len(x)) < 0.5
    seen, seen_odd = x[~half], odd[~half]
    return {
        "table": name,
        "with anomalies": auc(library(seen, seed, x[half]), seen_odd),
        "without": auc(library(seen, seed, x[half & ~odd]), seen_odd),
        "without, 8,192 rows a tree": auc(library(seen, seed, x[half & ~odd], 8192), seen_odd),
    }


clean = pd.DataFrame(side_by_side(taught, [(name, seed) for name in tables for seed in SEEDS]))
clean = clean.groupby("table", sort=False).mean()
clean.round(4).reset_index()
```

**Output**

| table | with anomalies | without | without, 8,192 rows a tree |
| --- | --- | --- | --- |
| Http | 0.9998 | 0.9935 | 0.9987 |
| ForestCover | 0.8796 | 0.8632 | 0.9551 |
| Smtp | 0.8995 | 0.9024 | 0.9141 |
| Shuttle | 0.9969 | 0.9962 | 0.9983 |
| Mammography | 0.8518 | 0.8715 | 0.88 |
| Annthyroid | 0.8225 | 0.9226 | 0.8892 |
| Satellite | 0.7081 | 0.7975 | 0.8244 |
| Pima | 0.6921 | 0.7455 | 0.7438 |
| Breastw | 0.9901 | 0.9951 | 0.9951 |
| Ionosphere | 0.8448 | 0.9076 | 0.9076 |

## Tables the paper did not use

*Not in the paper.* The other tables that [ADBench](https://arxiv.org/abs/2206.09426) keeps, up to
50,000 rows and 200 columns. A few are other cuts of the paper's own data, such as *satimage-2* and
*thyroid*. ADBench ran 14 such methods on its tables, and found none clearly better than the rest.

The last table asks again whether small samples do better, now on real data. *All rows* means up to
32,768 a tree, and tables with no more than 256 rows are left out.

## Read 29 more tables

<sub>**kind** python</sub>

```python
# @name Read 29 more tables
# @fetch more_aloi https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/1_ALOI.npz
# @fetch more_campaign https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/5_campaign.npz
# @fetch more_cardio https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/6_cardio.npz
# @fetch more_cardiotocography https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/7_Cardiotocography.npz
# @fetch more_fault https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/12_fault.npz
# @fetch more_glass https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/14_glass.npz
# @fetch more_hepatitis https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/15_Hepatitis.npz
# @fetch more_landsat https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/19_landsat.npz
# @fetch more_letter https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/20_letter.npz
# @fetch more_lymphography https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/21_Lymphography.npz
# @fetch more_magic_gamma https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/22_magic.gamma.npz
# @fetch more_mnist https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/24_mnist.npz
# @fetch more_musk https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/25_musk.npz
# @fetch more_optdigits https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/26_optdigits.npz
# @fetch more_pageblocks https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/27_PageBlocks.npz
# @fetch more_pendigits https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/28_pendigits.npz
# @fetch more_satimage_2 https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/31_satimage-2.npz
# @fetch more_spambase https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/35_SpamBase.npz
# @fetch more_stamps https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/37_Stamps.npz
# @fetch more_thyroid https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/38_thyroid.npz
# @fetch more_vertebral https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/39_vertebral.npz
# @fetch more_vowels https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/40_vowels.npz
# @fetch more_waveform https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/41_Waveform.npz
# @fetch more_wbc https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/42_WBC.npz
# @fetch more_wdbc https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/43_WDBC.npz
# @fetch more_wilt https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/44_Wilt.npz
# @fetch more_wine https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/45_wine.npz
# @fetch more_wpbc https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/46_WPBC.npz
# @fetch more_yeast https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/47_yeast.npz
more_tables = {
    "ALOI": read(more_aloi),
    "campaign": read(more_campaign),
    "cardio": read(more_cardio),
    "Cardiotocography": read(more_cardiotocography),
    "fault": read(more_fault),
    "glass": read(more_glass),
    "Hepatitis": read(more_hepatitis),
    "landsat": read(more_landsat),
    "letter": read(more_letter),
    "Lymphography": read(more_lymphography),
    "magic.gamma": read(more_magic_gamma),
    "mnist": read(more_mnist),
    "musk": read(more_musk),
    "optdigits": read(more_optdigits),
    "PageBlocks": read(more_pageblocks),
    "pendigits": read(more_pendigits),
    "satimage-2": read(more_satimage_2),
    "SpamBase": read(more_spambase),
    "Stamps": read(more_stamps),
    "thyroid": read(more_thyroid),
    "vertebral": read(more_vertebral),
    "vowels": read(more_vowels),
    "Waveform": read(more_waveform),
    "WBC": read(more_wbc),
    "WDBC": read(more_wdbc),
    "Wilt": read(more_wilt),
    "wine": read(more_wine),
    "WPBC": read(more_wpbc),
    "yeast": read(more_yeast),
}
described(more_tables).round(2)
```

**Output**

| table | rows | columns | anomalies, % |
| --- | --- | --- | --- |
| ALOI | 49534 | 27 | 3.04 |
| campaign | 41188 | 62 | 11.27 |
| cardio | 1831 | 21 | 9.61 |
| Cardiotocography | 2114 | 21 | 22.04 |
| fault | 1941 | 27 | 34.67 |
| glass | 214 | 7 | 4.21 |
| Hepatitis | 80 | 19 | 16.25 |
| landsat | 6435 | 36 | 20.71 |
| letter | 1600 | 32 | 6.25 |
| Lymphography | 148 | 18 | 4.05 |
| magic.gamma | 19020 | 10 | 35.16 |
| mnist | 7603 | 100 | 9.21 |
| musk | 3062 | 166 | 3.17 |
| optdigits | 5216 | 64 | 2.88 |
| PageBlocks | 5393 | 10 | 9.46 |
| pendigits | 6870 | 16 | 2.27 |
| satimage-2 | 5803 | 36 | 1.22 |
| SpamBase | 4207 | 57 | 39.91 |
| Stamps | 340 | 9 | 9.12 |
| thyroid | 3772 | 6 | 2.47 |

*…showing 20 of 29 rows*

## The same methods on tables the paper did not use

<sub>**kind** python</sub>

```python
# @name The same methods on tables the paper did not use
more_compared = compare(
    more_tables,
    {
        "distance": (distance, np.inf),
        "LOF": (density, np.inf),
        "histograms": (histograms, np.inf),
    },
)
RIVALS = ["distance", "LOF", "histograms"]


def ahead(table):
    """On how many tables the forest is ahead of each rival, and by how much on average."""
    away = pd.DataFrame({name: table["isolation forest"] - table[name] for name in RIVALS})
    return pd.DataFrame(
        {
            "the forest against": RIVALS,
            "better on": (away > 0).sum().to_numpy(),
            "of": away.notna().sum().to_numpy(),
            "average difference": away.mean().to_numpy(),
        }
    ).set_index("the forest against")


more_ahead = ahead(more_compared)
more_ahead.round(3).reset_index()
```

**Output**

| the forest against | better on | of | average difference |
| --- | --- | --- | --- |
| distance | 16 | 29 | 0.039 |
| LOF | 20 | 29 | 0.104 |
| histograms | 18 | 29 | 0.007 |

## Where the forest is ahead, and where it is not

<sub>**kind** python</sub>

```python
# @name Where the forest is ahead, and where it is not
plt.style.use("strata")
everything = pd.concat([compared, more_compared])
ordered = everything.sort_values("isolation forest")
fig, ax = plt.subplots(figsize=(8, 8.6))
places = np.arange(len(ordered))
for name, marker, color in (("distance", "s", "C1"), ("histograms", "^", "C2")):
    ax.plot(ordered[name], places, marker, color=color, ms=5, label=name, alpha=0.85)
ax.plot(ordered["isolation forest"], places, "o", color="C0", ms=7, label="isolation forest")
ax.axvline(0.5, color="0.6", lw=1, ls="--")
ax.set_yticks(places, [f"{n} *" if n in compared.index else n for n in ordered.index], fontsize=8)
ax.set_xlabel("area under the curve (* in the paper; dashed: no better than chance)")
ax.legend(loc="lower right")
fig.tight_layout()
fig
```

![cell output](results/2.png)

## Small samples or all the rows, on real tables

<sub>**kind** python</sub>

```python
# @name Small samples or all the rows, on real tables
MOST = 32_768


def small_or_whole(name, seed):
    x, odd = {**tables, **more_tables}[name]
    seen, seen_odd = fewer_to_score(x, odd)
    return {
        "table": name,
        "256 rows a tree": auc(library(seen, seed, x), seen_odd),
        "all rows": auc(library(seen, seed, x, MOST), seen_odd),
    }


both_ways = pd.DataFrame(
    side_by_side(
        small_or_whole,
        # Where a table has no more than 256 rows the two are the same.
        [(n, s) for n, (x, _) in {**tables, **more_tables}.items() if len(x) > ROWS for s in SEEDS],
    )
)
both_ways = both_ways.groupby("table", sort=False).mean()
small_gain = both_ways["256 rows a tree"] - both_ways["all rows"]
pd.DataFrame(
    [
        ("Small samples better by 0.01 or more", (small_gain >= 0.01).sum()),
        ("Within 0.01 of each other", (small_gain.abs() < 0.01).sum()),
        ("All rows better by 0.01 or more", (small_gain <= -0.01).sum()),
    ],
    columns=["256 rows a tree, or all", "tables"],
)
```

**Output**

| 256 rows a tree, or all | tables |
| --- | --- |
| Small samples better by 0.01 or more | 5 |
| Within 0.01 of each other | 16 |
| All rows better by 0.01 or more | 11 |

## Can you use what it finds?

*Not in the paper.* The area under the curve looks at the whole table. Somebody who has to check
rows by hand looks at the top of the list. How many of the first 100 rows are anomalies? And what
does the paper's rule give, that a score of 0.6 or more may be one?

The last column asks something else. The trees cut one column at a time. Mix the columns, so that
each new one is a bit of every old one, and all distances stay the same. Does the forest's answer?
That it can change is known from [Hariri and others (2018)](https://arxiv.org/abs/1811.02141).

## What a score is worth

<sub>**kind** python</sub>

```python
# @name What a score is worth
def first_listed(name, seed):
    x, odd = tables[name]
    score = isolation(x, seed)
    first, flagged = np.argsort(-score)[:100], score >= 0.6
    draw = np.random.default_rng(seed)
    turn, _ = np.linalg.qr(draw.normal(size=(x.shape[1], x.shape[1])))
    return {
        "table": name,
        "anomalies, %": 100 * odd.mean(),
        "anomalies in the first 100": odd[first].sum(),
        "scored 0.6 or more, %": 100 * flagged.mean(),
        "of these, anomalies, %": 100 * odd[flagged].mean() if flagged.any() else np.nan,
        "AUC": auc(score, odd),
        "AUC, columns mixed": auc(isolation(same_spread(x) @ turn, seed), odd),
    }


worth = pd.DataFrame(side_by_side(first_listed, [(name, s) for name in tables for s in SEEDS]))
worth = worth.groupby("table", sort=False).mean()
worth.round(2).reset_index()
```

**Output**

| table | anomalies, % | anomalies in the first 100 | scored 0.6 or more, % | of these, anomalies, % | AUC | AUC, columns mixed |
| --- | --- | --- | --- | --- | --- | --- |
| Http | 0.39 | 53.5 | 2.03 | 19.47 | 1 | 1 |
| ForestCover | 0.96 | 6 | 0.77 | 8.95 | 0.88 | 0.93 |
| Smtp | 0.03 | 0 | 4.15 | 0.53 | 0.91 | 0.9 |
| Shuttle | 7.15 | 98.7 | 3.97 | 99.38 | 1 | 0.99 |
| Mammography | 2.32 | 39.4 | 2.45 | 23.95 | 0.86 | 0.86 |
| Annthyroid | 7.42 | 60.4 | 2.39 | 54.35 | 0.82 | 0.68 |
| Satellite | 31.64 | 94.1 | 0.99 | 94.38 | 0.7 | 0.68 |
| Pima | 34.9 | 56.2 | 0.59 | 63.33 | 0.67 | 0.68 |
| Breastw | 34.99 | 97.9 | 7.53 | 98.46 | 0.99 | 0.98 |
| Ionosphere | 35.9 | 76.8 | 7.55 | 99.23 | 0.85 | 0.86 |

## Next to the paper

The area under the curve, on average over ten forests.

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


def wins(rival, names):
    """On how many of these tables the forest does at least as well."""
    names = [name for name in names if pd.notna(compared.loc[name, rival])]
    return sum(compared.loc[names, "isolation forest"] >= compared.loc[names, rival]), len(names)


by_distance, by_density = wins("distance", large), wins("LOF", compared.index)
by_forest = wins("random forest", compared.index)
over_pairs = timed["every pair of rows, s"] / timed["isolation forest, s"]
more_trees = by_trees.loc[500, "Satellite"] - by_trees.loc[TREES, "Satellite"]
http_drop = by_rows["Http"].max() - by_rows.loc[128:, "Http"].min()
cover_drop = by_rows["ForestCover"].max() - by_rows.loc[512:, "ForestCover"].min()
crowd_gain = crowded["128 rows a tree"] - crowded["all rows"]
picked, alone = noisy["... picking columns"], noisy["isolation forest"]
lost = {
    (name, kind): alone[name, "none"] - picked[name, kind]
    for name in ("Mammography", "Annthyroid")
    for kind in ("flat", "long tails")
}
flat_distance = noisy["distance"].xs("flat", level="noise")
clean_loss = clean["with anomalies"] - clean["without"]

claims = pd.DataFrame(
    [
        (
            "It finds anomalies better than ORCA on every table over 1,000 rows, than LOF on 7 of "
            "8 and than a random forest on 4 of 4",
            f"better than distance on {by_distance[0]} of {by_distance[1]}, than LOF on "
            f"{by_density[0]} of {by_density[1]}, than a random forest on {by_forest[0]} of "
            f"{by_forest[1]}",
            word([by_distance[0] >= 6, by_density[0] >= 6, by_forest[0] >= 2]),
        ),
        (
            "Its time grows in line with the rows, and is far below ORCA's: 16 seconds and 9,487 "
            "on Http",
            f"time grows as rows to the power {power:.2f}; every pair of rows takes "
            f"{over_pairs.min():.1f} to {over_pairs.max():.0f} times as long",
            word([power <= 1.15, over_pairs.min() > 1]),
        ),
        (
            "Few trees and small samples are enough: Http is at its best from 128 rows a tree, "
            "ForestCover from 512",
            f"500 trees, not 100: {more_trees:+.3f} on Satellite; from there on at most "
            f"{http_drop:.3f} below the best on Http and {cover_drop:.3f} on ForestCover",
            word([abs(more_trees) <= 0.01, http_drop <= 0.01, cover_drop <= 0.05]),
        ),
        (
            "Small samples do better, since anomalies hide in a crowd: 0.91 with 128 rows a tree "
            "and 0.67 with all 4,096",
            "with all rows "
            + ", ".join(
                f"{row['all rows']:.2f} (crowds {width:g} as wide as the cloud)"
                for (width, _), row in crowded.iterrows()
            ),
            word(crowd_gain >= 0.10),
        ),
        (
            "It handles 506 columns of noise if each tree picks columns by kurtosis; ORCA falls to "
            "about 0.5",
            ", ".join(
                f"{name} {alone[name, 'none']:.2f} to {picked[name, 'flat']:.2f} (distance "
                f"{flat_distance[name]:.2f})"
                for name in flat_distance.index
            ),
            word(
                [lost[name, "flat"] <= 0.05 for name in flat_distance.index]
                + [value <= 0.60 for value in flat_distance]
            ),
        ),
        (
            "It works when it learns from ordinary rows alone: Http 0.9997 to 0.9919, ForestCover "
            "0.8817 to 0.8802",
            ", ".join(
                f"{name} {clean.loc[name, 'with anomalies']:.4f} to "
                f"{clean.loc[name, 'without']:.4f}"
                for name in ("Http", "ForestCover")
            ),
            word(clean_loss[["Http", "ForestCover"]] <= 0.02),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
```

**Output**

| the paper says | here | verdict |
| --- | --- | --- |
| It finds anomalies better than ORCA on every table over 1,000 rows, than LOF on 7 of 8 and than a random forest on 4 of 4 | better than distance on 7 of 7, than LOF on 7 of 8, than a random forest on 2 of 3 | holds |
| Its time grows in line with the rows, and is far below ORCA's: 16 seconds and 9,487 on Http | time grows as rows to the power 1.06; every pair of rows takes 1.5 to 479 times as long | holds |
| Few trees and small samples are enough: Http is at its best from 128 rows a tree, ForestCover from 512 | 500 trees, not 100: +0.001 on Satellite; from there on at most 0.008 below the best on Http and 0.035 on ForestCover | holds |
| Small samples do better, since anomalies hide in a crowd: 0.91 with 128 rows a tree and 0.67 with all 4,096 | with all rows 0.57 (crowds 0.1 as wide as the cloud), 0.78 (crowds 0.3 as wide as the cloud), 0.89 (crowds 1 as wide as the cloud) | in part |
| It handles 506 columns of noise if each tree picks columns by kurtosis; ORCA falls to about 0.5 | Mammography 0.86 to 0.85 (distance 0.69), Annthyroid 0.82 to 0.83 (distance 0.57) | in part |
| It works when it learns from ordinary rows alone: Http 0.9997 to 0.9919, ForestCover 0.8817 to 0.8802 | Http 0.9998 to 0.9935, ForestCover 0.8796 to 0.8632 | holds |

## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. What differs from the
paper, and what was settled later:

- The tables are the ones ADBench keeps. Arrhythmia is not among them, and Annthyroid has 7,200
  rows there, not 6,832. ORCA itself was not run: *distance* is what it looks for, worked out
  exactly.
- The paper leaves out how its made data, Mulcross, were set up. The first guess, at the distance it
  names, gave 1.00 with 128 rows a tree and 0.97 with all, where the paper has 0.91 and 0.67, so it
  was not the paper's data. The distance is now the one that gives its 0.91. That was settled after
  the first results, and it makes the verdict better: by the first guess the claim did not hold.
- With 506 columns of flat noise the paper's ORCA falls to about 0.5. Here distance keeps 0.69 on
  Mammography, and the mark asks for 0.60, so that claim holds in part. What it says about the
  forest itself holds.

## The main claims, tested

<sub>**kind** python</sub>

```python
# @name The main claims, tested
NOTHING = ("", "not tested")
own = [*zip(claims["here"], claims["verdict"], strict=True)]
# Timings wander, so only a fifth less time or better counts as faster.
over_tree = timed["scikit-learn's, s"] <= 0.8 * timed["k-d tree, s"]
others = clean_loss.drop(["Http", "ForestCover"])
small_better, whole_better = (small_gain >= 0.01).sum(), (small_gain <= -0.01).sum()

MAIN = [
    (
        "It finds anomalies better than methods that go by distance, density or a random forest",
        "abstract; its table 3",
        own[0],
        (
            f"{len(more_compared)} other tables: better than "
            + ", ".join(f"{name} on {row['better on']:.0f}" for name, row in more_ahead.iterrows()),
            word(more_ahead["better on"] > more_ahead["of"] / 2),
        ),
    ),
    (
        "It is fast: its time grows in line with the rows, with no search for neighbors",
        "abstract, sections 4 to 6; its table 3",
        own[1],
        (
            f"clearly faster than a k-d tree on {over_tree.sum()} of {len(over_tree)} tables, both "
            "scikit-learn's",
            word([over_tree.sum() >= 5]),
        ),
    ),
    (
        "Few trees and small samples are enough",
        "sections 1, 5.1 and 5.2; its figures 5 and 6",
        own[2],
        NOTHING,
    ),
    (
        "Small samples do better than all the rows, since anomalies hide each other",
        "sections 1 and 3; its figure 4",
        own[3],
        (
            f"{len(small_gain)} real tables: small samples better on {small_better}, all rows "
            f"better on {whole_better}",
            word([small_better > whole_better]),
        ),
    ),
    (
        "It handles hundreds of irrelevant columns, picking columns by kurtosis",
        "section 5.3; its figure 7",
        own[4],
        (
            "noise with long tails: "
            + ", ".join(
                f"{name} {alone[name, 'none']:.2f} to {picked[name, 'long tails']:.2f}"
                for name in flat_distance.index
            ),
            word(lost[name, "long tails"] <= 0.05 for name in flat_distance.index),
        ),
    ),
    (
        "It works when it learns from ordinary rows alone",
        "abstract, section 5.4",
        own[5],
        (
            f"the other {len(others)} tables: at most 0.02 lower on {(others <= 0.02).sum()}",
            word([(others <= 0.02).sum() >= 6]),
        ),
    ),
]
main_claims = pd.DataFrame(
    [(claim, where, *here, *beyond) for claim, where, here, beyond in MAIN],
    columns=["main claim", "where", "on its own setup", "there", "beyond it", "beyond"],
)
main_claims
```

**Output**

| main claim | where | on its own setup | there | beyond it | beyond |
| --- | --- | --- | --- | --- | --- |
| It finds anomalies better than methods that go by distance, density or a random forest | abstract; its table 3 | better than distance on 7 of 7, than LOF on 7 of 8, than a random forest on 2 of 3 | holds | 29 other tables: better than distance on 16, LOF on 20, histograms on 18 | holds |
| It is fast: its time grows in line with the rows, with no search for neighbors | abstract, sections 4 to 6; its table 3 | time grows as rows to the power 1.06; every pair of rows takes 1.5 to 479 times as long | holds | clearly faster than a k-d tree on 4 of 7 tables, both scikit-learn's | does not hold |
| Few trees and small samples are enough | sections 1, 5.1 and 5.2; its figures 5 and 6 | 500 trees, not 100: +0.001 on Satellite; from there on at most 0.008 below the best on Http and 0.035 on ForestCover | holds |  | not tested |
| Small samples do better than all the rows, since anomalies hide each other | sections 1 and 3; its figure 4 | with all rows 0.57 (crowds 0.1 as wide as the cloud), 0.78 (crowds 0.3 as wide as the cloud), 0.89 (crowds 1 as wide as the cloud) | in part | 32 real tables: small samples better on 5, all rows better on 11 | does not hold |
| It handles hundreds of irrelevant columns, picking columns by kurtosis | section 5.3; its figure 7 | Mammography 0.86 to 0.85 (distance 0.69), Annthyroid 0.82 to 0.83 (distance 0.57) | in part | noise with long tails: Mammography 0.86 to 0.51, Annthyroid 0.82 to 0.74 | does not hold |
| It works when it learns from ordinary rows alone | abstract, section 5.4 | Http 0.9998 to 0.9935, ForestCover 0.8796 to 0.8632 | holds | the other 8 tables: at most 0.02 lower on 8 | holds |

## Use it

- **Your own table.** `isolation(table, seed)` scores each row of an array of numbers, with none
  missing. For large tables use scikit-learn's `IsolationForest`, which gives almost the same
  scores.
- **Look at the top of the list, not at the area under the curve.** Check the first 50 rows by hand
  before you trust the rest.
- **Try histograms first.** They are simpler, they say which column was odd, and here they come
  close.
- **Do not take 256 rows a tree as settled.** On ForestCover, and on twice as many tables as not,
  more was better.
- **Leave out known anomalies, if you can.** On Annthyroid that is worth 0.10.
- **Cite the paper** for the idea: Liu, Ting and Zhou, *Isolation Forest*, ICDM 2008. Cite this
  notebook for the check.

*Data: [ADBench](https://github.com/Minqi824/ADBench) of Han and others, which took most tables from
the [ODDS library](https://odds.cs.stonybrook.edu/) and the UCI repository.*
