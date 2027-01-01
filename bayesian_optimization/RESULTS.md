# Practical Bayesian Optimization, rebuilt

Jasper Snoek, Hugo Larochelle and Ryan Adams, NeurIPS 2012
([paper](https://arxiv.org/abs/1206.2944)).

Every model has settings that someone must choose, and each choice may take hours to try. *Practical
Bayesian Optimization of Machine Learning Algorithms* let a small statistical model choose the next
try, and made that work with little care from its user. Much of today's tuning of settings comes
from it.

This notebook writes the method in NumPy and SciPy, and repeats four of its five tests: a hilly
function, the four settings of a model that reads digits, and two slow models whose results the
authors shared. Its rivals are another clever method,
and tries picked by chance.

**What came out**

- **The method works.** On the hilly function it is near the lowest point after 17 tries. The
  tree-Parzen method does not get there in 50, and by chance it takes about 100.
- **On the paper's own table for a model of topics** half of the searches find the best of 288
  settings within 16 tries. By chance that takes 144.
- **On the digits' settings everyone does well.** It is as good after 32 tries as the tree-Parzen
  method after 60, and a little better than twice as many tries by chance. The gaps are small.
- **Minding the clock pays.** Counting how long each try takes finds good settings in under half
  the time. Trying three at once is a little less than twice as fast.
- **Averaging over the belief's settings gains nothing certain here**, and neither does the paper's
  choice of kernel, even on the problem where the paper found it clearly ahead. One best guess and
  the usual kernel do about as well.

That tries by chance are hard to beat was shown by
[Bergstra and Bengio (JMLR 2012)](https://jmlr.org/papers/v13/bergstra12a.html) in the same year.

## Read the digits

<sub>**kind** python</sub>

```python
# @name Read the digits
# @fetch digits_train https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz
# @fetch digits_train_labels https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz
import gzip

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits


def numbers(path, header):
    return np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8, offset=header)


pictures = (numbers(digits_train, 16).reshape(-1, 784) / 255).astype("f4")
answers = numbers(digits_train_labels, 8).astype(int)
mixed = np.random.default_rng(0).permutation(len(answers))
held, learned = mixed[:10000], mixed[10000:]
pd.DataFrame([{"to learn from": len(learned), "to choose on": len(held)}])
```

**Output**

| to learn from | to choose on |
| --- | --- |
| 50000 | 10000 |

## Believe, then try

Each try takes minutes or days, so spend a second on choosing the next one. From the tries so far,
form a **belief** about all the others: what the result is likely to be, and how sure that is. Then
take the one that can be expected to beat the best so far by the most. That is Bayesian
optimization.

The belief has settings of its own, such as how quickly results change along each direction. The
usual way picks the ones that fit best. The paper's way draws ten plausible sets of them and
averages what they expect.

## What to believe between the tries

<sub>**kind** python</sub>

```python
# @name What to believe between the tries
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.stats import norm

# A belief is a Gaussian process. Its own settings are in one list, as logarithms: how far apart
# two tries still have to do with each other, in each direction, how large the swings are, how much
# is noise, and then the average. All tries are scaled to between 0 and 1, and all results to an
# average of 0 and a spread of 1.


def alike(a, b, lengths, kernel):
    square = (((a[:, None] - b[None]) / lengths) ** 2).sum(axis=2)
    if kernel == "squared exponential":
        return np.exp(-square / 2)
    far = np.sqrt(5 * square)  # Matern 5/2
    return (1 + far + 5 * square / 3) * np.exp(-far)


def settle(settings, x, kernel):
    """The belief's table of how alike all tries are, as a triangle."""
    swing, noise = np.exp(settings[-3]), np.exp(settings[-2])
    table = swing * alike(x, x, np.exp(settings[:-3]), kernel)
    return np.linalg.cholesky(table + (noise + 1e-6) * np.eye(len(x)))


def how_likely(settings, x, y, kernel):
    """The log of how well these settings fit what was seen, and how plausible they are at all."""
    lengths, swing, noise, average = settings[:-3], settings[-3], settings[-2], settings[-1]
    if lengths.max() > np.log(2) or lengths.min() < -5 or abs(average) > 3 or noise < -14:
        return -np.inf
    if noise > 0 or abs(swing) > 7:
        return -np.inf
    try:
        half = settle(settings, x, kernel)
    except np.linalg.LinAlgError:
        return -np.inf
    off = solve_triangular(half, y - average, lower=True, check_finite=False)
    fit = -0.5 * off @ off - np.log(np.diag(half)).sum()
    # Noise is most likely small (a horseshoe), and the swings about as large as the results'.
    return fit + np.log(np.log1p(0.01 / np.exp(noise))) - 0.5 * swing**2


def first_settings(count):
    return np.append(np.full(count, np.log(0.5)), [0.0, -6.0, 0.0])


def slice_once(settings, x, y, kernel, draw):
    """Slice sampling: move each setting in turn to another that is about as plausible."""
    settings = settings.copy()
    here = how_likely(settings, x, y, kernel)
    for one in draw.permutation(len(settings)):
        level = here + np.log(draw.random())
        low = settings[one] - draw.random()
        high = low + 1

        def at(value, one=one):
            trial = settings.copy()
            trial[one] = value
            return how_likely(trial, x, y, kernel)

        for _ in range(8):
            if at(low) <= level:
                break
            low -= 1
        for _ in range(8):
            if at(high) <= level:
                break
            high += 1
        while True:
            value = draw.uniform(low, high)
            there = at(value)
            if there > level:
                settings[one], here = value, there
                break
            if value < settings[one]:
                low = value
            else:
                high = value
    return settings


LOW, HIGH = (-5.0, -7.0, -14.0, -3.0), (np.log(2), 7.0, 0.0, 3.0)


def slope_too(settings, x, y, kernel):
    """Less of `how_likely` is better here, and its slope along each setting comes with it."""
    lengths, swing, noise, average = np.exp(settings[:-3]), *np.exp(settings[-3:-1]), settings[-1]
    apart = ((x[:, None] - x[None]) / lengths) ** 2
    table = swing * alike(x, x, lengths, kernel)
    half = np.linalg.cholesky(table + (noise + 1e-6) * np.eye(len(x)))
    back = cho_solve((half, True), np.eye(len(x)), check_finite=False)
    pull = back @ (y - average)
    each = np.outer(pull, pull) - back
    if kernel == "squared exponential":
        falls = table
    else:
        far = np.sqrt(5 * apart.sum(axis=2))
        falls = swing * 5 / 3 * (1 + far) * np.exp(-far)
    small = 0.01 / noise
    slope = np.empty(len(settings))
    slope[:-3] = 0.5 * np.einsum("ij,ij,ijk->k", each, falls, apart)
    slope[-3] = 0.5 * (each * table).sum() - settings[-3]
    slope[-2] = 0.5 * noise * np.trace(each) - small / (1 + small) / np.log1p(small)
    slope[-1] = pull.sum()
    fit = -0.5 * (y - average) @ pull - np.log(np.diag(half)).sum()
    return -(fit + np.log(np.log1p(small)) - 0.5 * settings[-3] ** 2), -slope


def settings_for(x, y, kernel, averaged, last, draw):
    """Ten plausible settings, or the single best ones, found from six places."""
    if averaged:
        found, now = [], last
        for _ in range(10):
            now = slice_once(now, x, y, kernel, draw)
            found.append(now)
        return found
    sides = x.shape[1]
    low, high = (np.append(np.full(sides, one[0]), one[1:]) for one in (LOW, HIGH))
    found = [
        minimize(
            slope_too,
            begin,
            (x, y, kernel),
            "L-BFGS-B",
            jac=True,
            bounds=list(zip(low, high, strict=True)),
        )
        for begin in (last, first_settings(sides), *draw.uniform(low, high, (4, sides + 3)))
    ]
    return [min(found, key=lambda one: one.fun).x]


def foretell(settings, x, y, new, kernel):
    """The middle and the spread of what is believed of new tries."""
    half = settle(settings, x, kernel)
    swing, average = np.exp(settings[-3]), settings[-1]
    across = swing * alike(x, new, np.exp(settings[:-3]), kernel)
    middle = average + across.T @ cho_solve((half, True), y - average, check_finite=False)
    known = solve_triangular(half, across, lower=True, check_finite=False)
    return middle, np.sqrt(np.maximum(swing - (known**2).sum(axis=0), 1e-12))


def expected_gain(middle, spread, best):
    """By how much a try is expected to beat the best so far."""
    z = (best - middle) / spread
    return spread * (z * norm.cdf(z) + norm.pdf(z))


def gain_of(new, x, y, found, kernel, waiting=None, draw=None, seconds=None):
    """The expected gain of each new try, averaged over the settings. Tries that still run are
    given made-up results that fit the belief, five times over. With the logs of how long tries
    took, it is the gain per second."""
    total = np.zeros(len(new))
    for settings in found:
        if waiting is None or not len(waiting):
            total += expected_gain(*foretell(settings, x, y, new, kernel), y.min())
            continue
        for _ in range(5):
            seen_x, seen_y = x, y
            for one in waiting:
                middle, spread = foretell(settings, seen_x, seen_y, one[None], kernel)
                seen_x = np.vstack([seen_x, one])
                seen_y = np.append(seen_y, draw.normal(middle[0], spread[0]))
            total += expected_gain(*foretell(settings, seen_x, seen_y, new, kernel), seen_y.min())
    if seconds is not None:
        logs, scale = (seconds - seconds.mean()) / seconds.std(), seconds.std()
        fitted = settings_for(x, logs, kernel, False, first_settings(x.shape[1]), draw)[0]
        total /= np.exp(scale * foretell(fitted, x, logs, new, kernel)[0])
    return total
```

## Ways to search

<sub>**kind** python</sub>

```python
# @name Ways to search
from typing import NamedTuple


class Way(NamedTuple):
    """How the next try is chosen."""

    averaged: bool = True  # over the belief's own settings, or with the single best ones
    kernel: str = "Matern 5/2"
    at_once: int = 1
    per_second: bool = False
    other: str = ""  # "by chance" or "tree" for a search without such a belief


WAYS = {
    "GP, averaged": Way(),
    "GP, best guess": Way(averaged=False),
    "tree-Parzen": Way(other="tree"),
    "by chance": Way(other="by chance"),
}


def parzen(points, new):
    """A hill on each point, as wide as the way to its neighbours, and a flat part."""
    density = np.zeros(len(new))
    for one in range(points.shape[1]):
        centers = np.append(points[:, one], 0.5)
        order = centers.argsort()
        ends = np.concatenate([[0], centers[order], [1]])
        wide = np.empty(len(centers))
        wide[order] = np.maximum(np.diff(ends)[:-1], np.diff(ends)[1:])
        wide = np.clip(wide, 1 / min(100, 1 + len(centers)), 1)
        wide[-1] = 1
        inside = norm.cdf((1 - centers) / wide) - norm.cdf(-centers / wide)
        hills = norm.pdf((new[:, one][:, None] - centers) / wide) / wide / inside
        density += np.log(hills.mean(axis=1))
    return density, (centers, wide)


def tree_try(x, y, draw):
    """Bergstra and others' method: split the tries into the best and the rest, and of 24 draws
    from the best take the one that is most typical of them against the rest."""
    good = int(np.ceil(0.25 * np.sqrt(len(y))))
    order = y.argsort()
    best, rest = x[order[:good]], x[order[good:]]
    new = np.empty((24, x.shape[1]))
    for one in range(x.shape[1]):
        centers, wide = parzen(best[:, [one]], new[:, :1] * 0 + 0.5)[1]
        which = draw.integers(0, len(centers), 24)
        drawn = draw.normal(centers[which], wide[which])
        while (out := (drawn < 0) | (drawn > 1)).any():
            drawn[out] = draw.normal(centers[which], wide[which])[out]
        new[:, one] = drawn
    return new[(parzen(best, new)[0] - parzen(rest, new)[0]).argmax()]


def search(way, play, tries, seed, sides, places=None):
    """Look for the lowest result of `play`, which takes a try between 0 and 1 in each direction
    and gives its result and the seconds it took. With `places`, only those may be tried. Gives
    all results and seconds in the order of the tries."""
    draw = np.random.default_rng(seed)
    x, y, seconds = np.empty((0, sides)), np.empty(0), np.empty(0)
    settings = first_settings(sides)

    def snap(one):
        """The nearest place that may be tried and was not."""
        if places is None:
            return one
        away = ((places - one) ** 2).sum(axis=1)
        for old in x:
            away[(places == old).all(axis=1)] = np.inf
        return places[away.argmin()]

    def by_chance():
        """Anywhere, or with `places` any that was not tried, each as likely as the others."""
        if places is None:
            return draw.random(sides)
        tried = (places[:, None] == x[None]).all(axis=2).any(axis=1)
        return draw.choice(places[~tried])

    def add(batch):
        nonlocal x, y, seconds
        for one in batch:
            result, took = play(one)
            x, y, seconds = np.vstack([x, one]), np.append(y, result), np.append(seconds, took)

    for _ in range(min(20 if way.other == "tree" else 2, tries)):
        add([by_chance()])
    while len(y) < tries:
        if way.other == "by chance":
            add([by_chance()])
            continue
        if way.other == "tree":
            add([snap(tree_try(x, y, draw))])
            continue
        scaled = (y - y.mean()) / (y.std() + 1e-12)
        found = settings_for(x, scaled, way.kernel, way.averaged, settings, draw)
        settings = found[-1]
        batch = np.empty((0, sides))
        for _ in range(min(way.at_once, tries - len(y))):
            know = {"waiting": batch, "draw": draw}
            if way.per_second:
                know["seconds"] = np.log(seconds)
            if places is None:
                near = np.clip(x[y.argmin()] + 0.05 * draw.normal(size=(200, sides)), 0, 1)
                new = np.vstack([draw.random((1000, sides)), near])
                top = new[gain_of(new, x, scaled, found, way.kernel, **know).argmax()]
                new = np.clip(top + 0.01 * draw.normal(size=(200, sides)), 0, 1)
                new[0] = top
            else:
                tried = np.vstack([x, batch])
                left = ~(places[:, None] == tried[None]).all(axis=2).any(axis=1)
                new = places[left]
                if len(new) > 1000:
                    new = new[draw.choice(len(new), 1000, replace=False)]
            gains = gain_of(new, x, scaled, found, way.kernel, **know)
            batch = np.vstack([batch, new[gains.argmax()]])
        add(batch)
    return y, seconds
```

## A hill with three lowest points

Branin and Hoo's function has two inputs, and is the usual first test. Its lowest value is 0.398.
The rivals are the **tree-Parzen** method, which compares where the good tries and the bad ones lie,
and tries picked by chance. Each way starts a hundred times.

## A hilly function with three lowest points

<sub>**kind** python</sub>

```python
# @name A hilly function with three lowest points
# @timeout 7200


def branin(one):
    """Branin and Hoo's function. Its lowest value is 0.398."""
    a, b = 15 * one[0] - 5, 15 * one[1]
    hill = (b - 5.1 / (4 * np.pi**2) * a**2 + 5 / np.pi * a - 6) ** 2
    return hill + 10 * (1 - 1 / (8 * np.pi)) * np.cos(a) + 10, 1.0


def so_far(way, play, tries, seed, sides, places=None):
    """The best result after each try."""
    with threadpool_limits(1):
        y, seconds = search(way, play, tries, seed, sides, places)
    return np.minimum.accumulate(y), np.cumsum(seconds)


def many(ways, runs, *given):
    """Every way, from as many starts, side by side."""
    jobs = [(name, seed) for name in ways for seed in range(runs)]
    found = Parallel(4)(
        delayed(so_far)(ways[name], given[0], given[1], s, *given[2:]) for name, s in jobs
    )
    return {name: [f for (n, _), f in zip(jobs, found, strict=True) if n == name] for name in ways}


hills = many(WAYS, 100, branin, 50, 2)
hill_bests = {name: np.array([best for best, _ in found]) for name, found in hills.items()}
pd.DataFrame(
    [
        {"way": name} | {f"after {n} tries": best[:, n - 1].mean() for n in (5, 10, 20, 30, 50)}
        for name, best in hill_bests.items()
    ]
).round(3)
```

**Output**

| way | after 5 tries | after 10 tries | after 20 tries | after 30 tries | after 50 tries |
| --- | --- | --- | --- | --- | --- |
| GP, averaged | 10.74 | 2.728 | 0.554 | 0.405 | 0.398 |
| GP, best guess | 16.61 | 3.533 | 0.561 | 0.42 | 0.413 |
| tree-Parzen | 12.11 | 5.944 | 2.515 | 1.702 | 1.028 |
| by chance | 12.11 | 5.944 | 2.515 | 1.968 | 1.455 |

## A model with four settings

Logistic regression reads digits, and has four settings: its rate, its penalty, how many digits it
takes at a time, and how often it goes over all of them. To let every way search many times, all
2,160 combinations are worked out once. A search may only try these, and each try then takes no
time.

The time that each would have taken is kept too. More passes take longer, so a search that minds the
clock should find good settings sooner.

## Every setting of a simple model that reads digits

<sub>**kind** python</sub>

```python
# @name Every setting of a simple model that reads digits
# @timeout 7200
from time import thread_time

RATES = np.geomspace(1e-4, 1, 10)
PENALTIES = (0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
BATCHES = (20, 50, 120, 300, 800, 2000)
PASSES = (5, 10, 20, 35, 60, 100)


def learn_digits(rate, penalty, batch):
    """Logistic regression by plain steps down the slope. Gives the share of the held digits that
    is wrong after so many passes over the others, and the processor's seconds it took to get there."""
    with threadpool_limits(1):
        x, y = pictures[learned], np.eye(10, dtype="f4")[answers[learned]]
        new, true = pictures[held], answers[held]
        weights, shift = np.zeros((784, 10), "f4"), np.zeros(10, "f4")
        draw = np.random.default_rng(0)
        wrong, seconds, spent = [], [], 0.0
        for done in range(1, PASSES[-1] + 1):
            began = thread_time()
            order = draw.permutation(len(x))
            for start in range(0, len(x), batch):
                some = order[start : start + batch]
                one = x[some]
                scores = one @ weights + shift
                share = np.exp(scores - scores.max(axis=1, keepdims=True))
                share /= share.sum(axis=1, keepdims=True)
                off = (share - y[some]) * np.float32(rate / len(some))
                weights *= np.float32(1 - min(1, rate * penalty))
                weights -= one.T @ off
                shift -= off.sum(axis=0)
            spent += thread_time() - began
            if done in PASSES:
                wrong.append(float(((new @ weights + shift).argmax(axis=1) != true).mean()))
                seconds.append(spent)
    return wrong, seconds


settings = [(r, p, b) for r in RATES for p in PENALTIES for b in BATCHES]
learned_all = Parallel(4)(delayed(learn_digits)(*one) for one in settings)
SIZES = (len(RATES), len(PENALTIES), len(BATCHES), len(PASSES))
wrong = np.array([w for w, _ in learned_all]).reshape(SIZES)
seconds = np.array([s for _, s in learned_all]).reshape(SIZES)
at = np.unravel_index(wrong.argmin(), SIZES)
pd.DataFrame(
    [
        {
            "settings": wrong.size,
            "lowest error": wrong.min(),
            "its rate": RATES[at[0]],
            "its penalty": PENALTIES[at[1]],
            "its batch": BATCHES[at[2]],
            "its passes": PASSES[at[3]],
            "middle error": np.median(wrong),
            "hours for all": seconds[..., -1].sum() / 3600,
        }
    ]
)
```

**Output**

| settings | lowest error | its rate | its penalty | its batch | its passes | middle error | hours for all |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2160 | 0.0821 | 0.1292 | 0 | 50 | 10 | 0.1461 | 1.075 |

## The same searches for the digits' settings

<sub>**kind** python</sub>

```python
# @name The same searches for the digits' settings
# @timeout 7200
TRIES, RUNS = 60, 60
places = np.stack(
    np.meshgrid(*(np.linspace(0, 1, count) for count in SIZES), indexing="ij"), axis=-1
).reshape(-1, 4)


def look_up(one):
    """A try is a place in the grid, whose result is known."""
    at = tuple(np.rint(one * (np.array(SIZES) - 1)).astype(int))
    return wrong[at], seconds[at]


SHORT = {
    "GP, best guess": WAYS["GP, best guess"],
    "tree-Parzen": WAYS["tree-Parzen"],
    "GP, squared exponential": Way(kernel="squared exponential"),
    "GP, three at once": Way(at_once=3),
}
# These three are compared by the clock too, and need enough tries to fill the time.
LONG = {
    "GP, averaged": WAYS["GP, averaged"],
    "GP, per second": Way(per_second=True),
    "by chance": WAYS["by chance"],
}
digit_runs = many(LONG, RUNS, look_up, 2 * TRIES, 4, places)
digit_runs |= many(SHORT, RUNS, look_up, TRIES, 4, places)
# Twice as many tries by chance, as with two machines in place of one.
twice = {
    "Branin-Hoo": many({"by chance": Way(other="by chance")}, 100, branin, 100, 2)["by chance"],
    "digits": many({"by chance": Way(other="by chance")}, 100, look_up, 2 * TRIES, 4, places)[
        "by chance"
    ],
}
digit_bests = {
    name: np.array([best[:TRIES] for best, _ in found]) for name, found in digit_runs.items()
}
pd.DataFrame(
    [
        {"way": name}
        | {f"after {n} tries": 100 * best[:, n - 1].mean() for n in (5, 10, 20, 30, 60)}
        for name, best in digit_bests.items()
    ]
).round(2)
```

**Output**

| way | after 5 tries | after 10 tries | after 20 tries | after 30 tries | after 60 tries |
| --- | --- | --- | --- | --- | --- |
| GP, averaged | 9.81 | 8.62 | 8.32 | 8.25 | 8.22 |
| GP, per second | 10.54 | 9.08 | 8.32 | 8.24 | 8.21 |
| by chance | 9.67 | 8.64 | 8.45 | 8.36 | 8.3 |
| GP, best guess | 9.92 | 8.67 | 8.3 | 8.24 | 8.21 |
| tree-Parzen | 9.67 | 8.64 | 8.45 | 8.29 | 8.25 |
| GP, squared exponential | 10.06 | 8.6 | 8.26 | 8.23 | 8.22 |
| GP, three at once | 9.67 | 8.61 | 8.27 | 8.25 | 8.22 |

## By the clock, and by the round

<sub>**kind** python</sub>

```python
# @name By the clock, and by the round
def at_time(name, clock):
    """The best error of each run at these times. Before the first result there is none, and a
    guess is wrong nine times of ten."""
    rows = []
    for best, spent in digit_runs[name]:
        done = np.searchsorted(spent, clock, side="right")
        rows.append(np.append(0.9, best)[done])
    return np.array(rows)


def rounds_to(name, mark, at_once=1):
    """After how many rounds the average best error is this low. The first two tries are a round
    each."""
    there = np.flatnonzero(digit_bests[name].mean(axis=0) <= mark)
    return 2 + int(np.ceil((there[0] - 1) / at_once)) if len(there) else np.inf


def minutes_to(name, mark, at_once=1):
    """After how many minutes the average best error is this low, when so many tries run side by
    side and the next ones wait for the slowest."""
    clock = np.linspace(0, whole, 1000)
    rows = []
    for best, spent in digit_runs[name]:
        each = np.diff(spent, prepend=0)
        # The first two tries come one after the other.
        groups = [[0], [1]] + [range(n, min(n + at_once, TRIES)) for n in range(2, TRIES, at_once)]
        ends = np.cumsum([each[list(group)].max() for group in groups])
        bests = np.append(0.9, [best[group[-1]] for group in groups])
        rows.append(bests[np.searchsorted(ends, clock, side="right")])
    there = np.flatnonzero(np.mean(rows, axis=0) <= mark)
    return clock[there[0]] / 60 if len(there) else np.inf


whole = np.mean([spent[TRIES - 1] for _, spent in digit_runs["GP, averaged"]])
by_then = {
    name: (whole * np.array([0.25, 0.5, 1]), at_time(name, whole * np.array([0.25, 0.5, 1])))
    for name in ("GP, averaged", "GP, per second", "by chance")
}
pd.DataFrame(
    [
        {"way": name}
        | {
            f"after {part} of {whole / 60:.0f} minutes": 100 * found[:, n].mean()
            for n, part in enumerate(("a quarter", "half", "all"))
        }
        for name, (_, found) in by_then.items()
    ]
).round(2)
```

**Output**

| way | after a quarter of 6 minutes | after half of 6 minutes | after all of 6 minutes |
| --- | --- | --- | --- |
| GP, averaged | 8.47 | 8.25 | 8.22 |
| GP, per second | 8.23 | 8.21 | 8.21 |
| by chance | 8.4 | 8.33 | 8.26 |

## Two tables from the paper itself

The paper worked out every setting of two slow models too, and its author gave the results to
others. One finds **topics in Wikipedia**: 288 settings, each of two to ten hours. The other looks
for **motifs in DNA**, short pieces that mark a place where a protein binds: 1,400 settings, each up
to 35 minutes. So both tests can be repeated with no learning at all.

## The paper's own tables of results

<sub>**kind** python</sub>

```python
# @name The paper's own tables of results
# @fetch topics_source https://raw.githubusercontent.com/automl/HPOlib/934a377b1c446cf8609c3c4d12a8e9b8f204f0f4/HPOlib/benchmarks/lda_on_grid.py
# @fetch motifs_source https://raw.githubusercontent.com/automl/HPOlib/934a377b1c446cf8609c3c4d12a8e9b8f204f0f4/HPOlib/benchmarks/svm_on_grid.py
import re


def read_numbers(path):
    """The rows of five numbers in this file: three settings, the result and the seconds. Each
    setting becomes its place among the values it can take, from 0 to 1."""
    rows = re.findall(r"\[([-\d., e]+)\]", path.read_text())
    rows = [row for row in (tuple(map(float, r.split(","))) for r in rows) if len(row) == 5]
    table = pd.DataFrame(rows, columns=["a", "b", "c", "result", "seconds"])
    table = table.drop_duplicates(["a", "b", "c"], keep="last")
    for one in "abc":
        table[one] = (table[one].rank(method="dense") - 1) / (table[one].nunique() - 1)
    return table.reset_index(drop=True)


paper_grids = {"topics": read_numbers(topics_source), "motifs": read_numbers(motifs_source)}
pd.DataFrame(
    [
        {
            "problem": name,
            "settings": len(table),
            "lowest result": table["result"].min(),
            "middle result": table["result"].median(),
            "days for all": table["seconds"].sum() / 86400,
        }
        for name, table in paper_grids.items()
    ]
).round(4)
```

**Output**

| problem | settings | lowest result | middle result | days for all |
| --- | --- | --- | --- | --- |
| topics | 288 | 1266 | 1533 | 68.17 |
| motifs | 1400 | 0.2411 | 0.281 | 7.364 |

## The same searches in the paper's tables

<sub>**kind** python</sub>

```python
# @name The same searches in the paper's tables
# @timeout 7200
GRID_TRIES = {"topics": 50, "motifs": 100}
# As in the paper, but for its parallel searches.
GRID_WAYS = {
    "topics": {
        "GP, averaged": WAYS["GP, averaged"],
        "GP, best guess": WAYS["GP, best guess"],
        "GP, per second": Way(per_second=True),
    },
    "motifs": {
        "GP, averaged": WAYS["GP, averaged"],
        "GP, squared exponential": Way(kernel="squared exponential"),
        "GP, per second": Way(per_second=True),
    },
}


def look_in(table):
    """A try is a row of this table."""
    known = {tuple(row[:3]): tuple(row[3:]) for row in table.to_numpy()}
    return lambda one: known[tuple(one)]


def after_days(found, days):
    """The average best result once this much time was spent."""
    at = [max(1, np.searchsorted(spent, days * 86400, side="right")) for _, spent in found]
    return np.mean([best[n - 1] for n, (best, _) in zip(at, found, strict=True)])


grid_runs = {}
for problem, table in paper_grids.items():
    spots, tries = table[["a", "b", "c"]].to_numpy(), GRID_TRIES[problem]
    grid_runs[problem] = many(GRID_WAYS[problem], 100, look_in(table), tries, 3, spots)
    chance = {"by chance": WAYS["by chance"]}
    grid_runs[problem] |= many(chance, 100, look_in(table), 2 * tries, 3, spots)
# A quarter of the time that the paper's way takes for all its tries.
quarter = {
    problem: np.mean([spent[-1] for _, spent in runs["GP, averaged"]]) / 4 / 86400
    for problem, runs in grid_runs.items()
}
pd.DataFrame(
    [
        {"problem": problem, "way": name}
        | {f"after {n} tries": np.mean([best[n - 1] for best, _ in found]) for n in (10, 20, 50)}
        | {
            "found the best by 50": np.mean([best[49] <= low for best, _ in found]),
            "days": quarter[problem],
            "after these days": after_days(found, quarter[problem]),
        }
        for problem, runs in grid_runs.items()
        for low in [paper_grids[problem]["result"].min()]
        for name, found in runs.items()
    ]
).round(4)
```

**Output**

| problem | way | after 10 tries | after 20 tries | after 50 tries | found the best by 50 | days | after these days |
| --- | --- | --- | --- | --- | --- | --- | --- |
| topics | GP, averaged | 1282 | 1267 | 1266 | 1 | 2.685 | 1284 |
| topics | GP, best guess | 1284 | 1268 | 1266 | 1 | 2.685 | 1286 |
| topics | GP, per second | 1286 | 1268 | 1266 | 1 | 2.685 | 1280 |
| topics | by chance | 1290 | 1277 | 1271 | 0.15 | 2.685 | 1288 |
| motifs | GP, averaged | 0.254 | 0.2467 | 0.2417 | 0.38 | 0.183 | 0.2445 |
| motifs | GP, squared exponential | 0.2526 | 0.2458 | 0.2415 | 0.36 | 0.183 | 0.2442 |
| motifs | GP, per second | 0.2573 | 0.2526 | 0.2428 | 0.2 | 0.183 | 0.2425 |
| motifs | by chance | 0.2539 | 0.2489 | 0.2443 | 0.04 | 0.183 | 0.2457 |

## The paper's figure 3, again

<sub>**kind** python</sub>

```python
# @name The paper's figure 3, again
import matplotlib.pyplot as plt

COLORS = {"GP, averaged": "C0", "GP, best guess": "C2", "tree-Parzen": "C1", "by chance": "C3"}


def draw_searches():
    plt.style.use("strata")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    for name, color in COLORS.items():
        axes[0].plot(np.arange(1, 51), hill_bests[name].mean(axis=0), color=color, label=name)
        axes[1].plot(
            np.arange(1, TRIES + 1), 100 * digit_bests[name].mean(axis=0), color=color, label=name
        )
    clock = np.linspace(0, by_then["GP, averaged"][0][-1], 200)[1:]
    for name, color in (("GP, averaged", "C0"), ("GP, per second", "C4"), ("by chance", "C3")):
        axes[2].plot(clock / 60, 100 * at_time(name, clock).mean(axis=0), color=color, label=name)
    axes[0].set(title="Branin-Hoo", xlabel="tries", ylabel="lowest value so far", ylim=(0, 12))
    axes[1].set(title="Digits", xlabel="tries", ylabel="lowest error so far, %", ylim=(8, 10))
    axes[2].set(title="Digits, by the clock", xlabel="minutes of learning", ylim=(8, 10))
    for ax in axes:
        ax.legend()
    return fig


draw_searches()
```

![cell output](results/1.png)

## The paper's figures 4 and 5, again

<sub>**kind** python</sub>

```python
# @name The paper's figures 4 and 5, again
def draw_tables():
    plt.style.use("strata")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    colors = COLORS | {"GP, squared exponential": "C5", "GP, per second": "C4"}
    for ax, (problem, runs) in zip(axes, grid_runs.items(), strict=True):
        tries = GRID_TRIES[problem]
        for name, found in runs.items():
            middle = np.mean([best[:tries] for best, _ in found], axis=0)
            ax.plot(np.arange(1, tries + 1), middle, color=colors[name], label=name)
        low = paper_grids[problem]["result"].min()
        ax.axhline(low, color="gray", lw=1, ls=":", label="the best of the table")
        ax.set(title=problem.capitalize(), xlabel="tries", ylabel="lowest result so far")
        ax.legend()
    axes[0].set_ylim(1260, 1350)
    axes[1].set_ylim(0.24, 0.28)
    return fig


draw_tables()
```

![cell output](results/2.png)

## Next to the paper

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


def lead(bests, better, other):
    """How much lower the best so far is, on average over a run, and the standard error."""
    a, b = bests[better].mean(axis=1), bests[other].mean(axis=1)
    return b.mean() - a.mean(), (a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)) ** 0.5


def first_below(bests, name, mark):
    there = np.flatnonzero(bests[name].mean(axis=0) <= mark)
    return there[0] + 1 if len(there) else np.inf


def tries_in_words(count):
    return f"{count:,.0f}" if np.isfinite(count) else "more than it had"


hill_lead = lead(hill_bests, "GP, averaged", "GP, best guess")
digit_lead = lead(digit_bests, "GP, averaged", "GP, best guess")
LOWEST = 0.397887
hill_tries = {n: first_below(hill_bests, n, LOWEST + 0.5) for n in WAYS}
tree_end = digit_bests["tree-Parzen"].mean(axis=0)[-1]
digit_tries = {n: first_below(digit_bests, n, tree_end) for n in WAYS}
clock_lead = by_then["GP, averaged"][1].mean(axis=0) - by_then["GP, per second"][1].mean(axis=0)
single_end = digit_bests["GP, averaged"].mean(axis=0)[TRIES // 2 - 1]
motif_bests = {
    name: np.array([best[:100] for best, _ in found]) for name, found in grid_runs["motifs"].items()
}
motif_lead = lead(motif_bests, "GP, averaged", "GP, squared exponential")
topic_runs = grid_runs["topics"]
topic_best = paper_grids["topics"]["result"].min()
there_by_50 = np.mean([best[49] <= topic_best for best, _ in topic_runs["GP, averaged"]])
topic_end = np.mean([best[49] for best, _ in topic_runs["GP, averaged"]])
topic_chance = np.mean([best[99] for best, _ in topic_runs["by chance"]])
rounds = [rounds_to("GP, averaged", single_end), rounds_to("GP, three at once", single_end, 3)]
minutes = [minutes_to("GP, averaged", single_end), minutes_to("GP, three at once", single_end, 3)]
claims = pd.DataFrame(
    [
        (
            "Averaging over the belief's own settings beats one best guess of them",
            f"the best so far is lower by {hill_lead[0]:.2f} (standard error {hill_lead[1]:.2f}) on "
            f"Branin-Hoo and by {100 * digit_lead[0]:.2f} points ({100 * digit_lead[1]:.2f}) on "
            "digits",
            word(gap > 2 * error for gap, error in (hill_lead, digit_lead)),
        ),
        (
            "It finds the lowest point of Branin-Hoo in less than half the tries of the "
            "tree-Parzen method",
            f"within 0.5 of it after {tries_in_words(hill_tries['GP, averaged'])} tries, against "
            f"{tries_in_words(hill_tries['tree-Parzen'])}",
            word([hill_tries["GP, averaged"] <= hill_tries["tree-Parzen"] / 2]),
        ),
        (
            "And so for the settings of a model that reads digits",
            f"as low as the other after {TRIES} tries ({100 * tree_end:.2f}% wrong) after "
            f"{tries_in_words(digit_tries['GP, averaged'])}",
            word([digit_tries["GP, averaged"] <= TRIES / 2]),
        ),
        (
            "Counting the seconds a try takes finds good settings sooner",
            "error lower by "
            + " and ".join(f"{100 * gap:.2f}" for gap in clock_lead[:2])
            + f" points after a quarter and half of {whole / 60:.0f} minutes",
            word(gap > 0 for gap in clock_lead[:2]),
        ),
        (
            "Several tries at once save time and lose little",
            f"three at once are as good after {rounds[1]} rounds as one at a time after "
            f"{rounds[0]}, and after {minutes[1]:.1f} minutes as the other after {minutes[0]:.1f}",
            word([rounds[1] <= rounds[0] / 2, minutes[1] <= minutes[0] / 2]),
        ),
        (
            "A Matern 5/2 kernel beats the usual squared exponential",
            f"motifs: the best so far is lower by {100 * motif_lead[0]:.3f} points (standard error "
            f"{100 * motif_lead[1]:.3f})",
            word([motif_lead[0] > 2 * motif_lead[1]]),
        ),
        (
            "On a model of Wikipedia's topics it beats a grid with far fewer tries",
            f"it finds the best of 288 settings within 50 tries in {there_by_50:.0%} of the "
            f"searches, and is at {topic_end:.1f} then; by chance it is {topic_chance:.1f} after 100",
            word([there_by_50 >= 0.5, topic_end < topic_chance]),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
```

**Output**

| the paper says | here | verdict |
| --- | --- | --- |
| Averaging over the belief's own settings beats one best guess of them | the best so far is lower by 0.60 (standard error 0.45) on Branin-Hoo and by 0.01 points (0.09) on digits | does not hold |
| It finds the lowest point of Branin-Hoo in less than half the tries of the tree-Parzen method | within 0.5 of it after 17 tries, against more than it had | holds |
| And so for the settings of a model that reads digits | as low as the other after 60 tries (8.25% wrong) after 32 | does not hold |
| Counting the seconds a try takes finds good settings sooner | error lower by 0.24 and 0.03 points after a quarter and half of 6 minutes | holds |
| Several tries at once save time and lose little | three at once are as good after 12 rounds as one at a time after 30, and after 1.6 minutes as the other after 2.9 | in part |
| A Matern 5/2 kernel beats the usual squared exponential | motifs: the best so far is lower by -0.019 points (standard error 0.043) | does not hold |
| On a model of Wikipedia's topics it beats a grid with far fewer tries | it finds the best of 288 settings within 50 tries in 100% of the searches, and is at 1266.2 then; by chance it is 1268.2 after 100 | holds |

## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. Where this notebook is
not quite like the paper:

- **The settings for digits are in a grid.** The paper searched freely between its smallest and
  largest values. Here all 2,160 combinations are worked out first, and a search picks among them,
  so that each way can search many times. It also goes over the digits at most 100 times, where the
  paper allows 2,000, so that tries differ less in how long they take.
- **Seconds are those the processor spent**, not those on the clock, so that they do not depend on
  what else the machine was doing.
- **The tree-Parzen method is written out here**, after its paper and the settings of its usual
  library, and begins with 20 tries by chance as that does.
- **Two rivals were made stronger after the first run.** The one best guess was not always the best
  fit, and the tree-Parzen method threw away tries that fell off the edge. Both are mended. A
  third run mended picks by chance in a grid, which had favoured its middle, and added the paper's
  own two tables. The results are those of the third run.
- **The paper's tables hold each setting's place, not its size.** A search sees the first, second
  and third value of a setting as equally far apart.
- **The two tables came later.** Their claims and marks were listed with the others, but sharpened
  after the first results on the other tests, before any search of the tables.
- **More starts than planned.** Each way first searched the digits' settings 20 times. That left so
  much to chance that it was raised to 60, and no mark was changed.

A cell that says *not tested* is one where there was nothing simple to add.

## The main claims, tested

<sub>**kind** python</sub>

```python
# @name The main claims, tested
NOTHING = ("", "not tested")
kernel_lead = lead(digit_bests, "GP, averaged", "GP, squared exponential")
chance_ends = {
    "Branin-Hoo": (
        hill_bests["GP, averaged"][:, -1],
        [best[-1] for best, _ in twice["Branin-Hoo"]],
    ),
    "digits": (digit_bests["GP, averaged"][:, -1], [best[-1] for best, _ in twice["digits"]]),
}
MAIN = [
    (0, "abstract; sections 3.2 and 4.1; figure 3", NOTHING),
    (
        1,
        "section 4.1; figure 3a",
        (
            "against twice as many tries by chance: "
            f"{chance_ends['Branin-Hoo'][0].mean():.2f} against "
            f"{np.mean(chance_ends['Branin-Hoo'][1]):.2f}",
            word([chance_ends["Branin-Hoo"][0].mean() < np.mean(chance_ends["Branin-Hoo"][1])]),
        ),
    ),
    (
        2,
        "section 4.1; figure 3b",
        (
            "against twice as many tries by chance: "
            f"{100 * chance_ends['digits'][0].mean():.2f} against "
            f"{100 * np.mean(chance_ends['digits'][1]):.2f}% wrong",
            word([chance_ends["digits"][0].mean() < np.mean(chance_ends["digits"][1])]),
        ),
    ),
    (3, "abstract; sections 3.2, 4.2 and 4.3", NOTHING),
    (4, "abstract; section 3.3; figures 4 and 5", NOTHING),
    (
        5,
        "sections 3.1 and 4.3; figure 5c",
        (
            f"digits: the best error so far is lower by {100 * kernel_lead[0]:.2f} points (standard "
            f"error {100 * kernel_lead[1]:.2f})",
            word([kernel_lead[0] > 2 * kernel_lead[1]]),
        ),
    ),
    (6, "section 4.2; figure 4", NOTHING),
]
OTHERS = [
    (
        "On a network for small photos it beats an expert by 3 points",
        "abstract; section 4.4; figure 6",
        NOTHING,
        NOTHING,
    ),
]
main_claims = pd.DataFrame(
    [
        (claims["the paper says"][n], where, claims["here"][n], claims["verdict"][n], *beyond)
        for n, where, beyond in MAIN
    ]
    + [(claim, where, *here, *beyond) for claim, where, here, beyond in OTHERS],
    columns=["main claim", "where", "on its own setup", "there", "beyond it", "beyond"],
)
main_claims
```

**Output**

| main claim | where | on its own setup | there | beyond it | beyond |
| --- | --- | --- | --- | --- | --- |
| Averaging over the belief's own settings beats one best guess of them | abstract; sections 3.2 and 4.1; figure 3 | the best so far is lower by 0.60 (standard error 0.45) on Branin-Hoo and by 0.01 points (0.09) on digits | does not hold |  | not tested |
| It finds the lowest point of Branin-Hoo in less than half the tries of the tree-Parzen method | section 4.1; figure 3a | within 0.5 of it after 17 tries, against more than it had | holds | against twice as many tries by chance: 0.40 against 0.89 | holds |
| And so for the settings of a model that reads digits | section 4.1; figure 3b | as low as the other after 60 tries (8.25% wrong) after 32 | does not hold | against twice as many tries by chance: 8.22 against 8.26% wrong | holds |
| Counting the seconds a try takes finds good settings sooner | abstract; sections 3.2, 4.2 and 4.3 | error lower by 0.24 and 0.03 points after a quarter and half of 6 minutes | holds |  | not tested |
| Several tries at once save time and lose little | abstract; section 3.3; figures 4 and 5 | three at once are as good after 12 rounds as one at a time after 30, and after 1.6 minutes as the other after 2.9 | in part |  | not tested |
| A Matern 5/2 kernel beats the usual squared exponential | sections 3.1 and 4.3; figure 5c | motifs: the best so far is lower by -0.019 points (standard error 0.043) | does not hold | digits: the best error so far is lower by -0.01 points (standard error 0.09) | does not hold |
| On a model of Wikipedia's topics it beats a grid with far fewer tries | section 4.2; figure 4 | it finds the best of 288 settings within 50 tries in 100% of the searches, and is at 1266.2 then; by chance it is 1268.2 after 100 | holds |  | not tested |
| On a network for small photos it beats an expert by 3 points | abstract; section 4.4; figure 6 |  | not tested |  | not tested |

## Use it

- **Use it when a try takes longer than a few seconds**, and there are few settings, say under ten.
  Choosing a try takes the method here about a twentieth of a second.
- **One best guess of the belief's own settings will do**, if it is looked for from several places.
  The paper's advice is to average over them, which made no certain difference here.
- **Count the clock** when some settings are much slower than others.
- **Always run tries by chance beside it**, with twice as many. If they do as well, the problem does
  not need more.
- **Ready-made.** [`Ax`](https://ax.dev) and [`BoTorch`](https://botorch.org), or
  [`Optuna`](https://optuna.org), whose usual way is the tree-Parzen method.
- **Cite the paper** for the idea: Snoek, Larochelle and Adams, *Practical Bayesian Optimization of
  Machine Learning Algorithms*, NeurIPS 2012. Cite this notebook for the check.

*Data: [MNIST](https://ossci-datasets.s3.amazonaws.com/mnist/) of LeCun, Cortes and Burges. The
results for topics and motifs are from the paper's authors, by way of
[HPOlib](https://github.com/automl/HPOlib).*
