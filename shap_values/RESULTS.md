# SHAP, rebuilt

Scott Lundberg and Su-In Lee, NeurIPS 2017 ([paper](https://arxiv.org/abs/1705.07874)).

A model says that you will not get the loan. Which of the things it knows about you did that, and by
how much? *A Unified Approach to Interpreting Model Predictions* answers with a way to share out
credit fairly that is from game theory and from 1953, and shows how to find the shares for any
model without trying everything. Its method, SHAP, is now one of the most used ways to explain a
model.

This notebook writes its methods and their rivals in a few lines each, repeats the paper's tests,
and then asks what the paper left open: what happens when the things a model knows go together?

**What came out**

- **Kernel SHAP** comes near the true shares with far fewer questions than taking random orders.
  After 200 questions it is off by 16 and 4% of all credit on two small trees, and random orders by
  32 and 62%.
- On the tree with 100 columns that is mostly because it first drops most of them with a lasso, a
  step that the paper names only in passing. Without it, it is off by 607% after 200 questions. LIME
  is off by 215%, and with the same lasso by 15%.
- SHAP gives the credit that people gave in the paper's two stories. LIME and the first DeepLIFT do
  not.
- To turn an 8 into a 3, SHAP finds the best pixels, but LIME is almost as good: it moves the
  network's mind by 32.1, and SHAP by 32.5. Bringing DeepLIFT nearer to SHAP does not help it here.
- One way back through a network gives nearly the same picture as Kernel SHAP, more than a
  thousand times as fast.
- **When columns go together, the definition and the practice part ways.** The paper defines SHAP by
  what a model expects given what is known, and then computes it as if columns had nothing to do
  with each other. On real patients the two put the same column first for 24 of 40, and put 31% of
  the credit on different columns.

That the two ways of filling in answer different questions has been shown by
[Janzing and others (2020)](https://arxiv.org/abs/1910.13413),
[Sundararajan and Najmi (2020)](https://arxiv.org/abs/1908.08474) and
[Aas and others (2021)](https://arxiv.org/abs/1903.10464), whose way to fill in is used here.

## Sharing out the credit

A model gives an answer. How much of it is due to each thing it was told? Ask it again with only
some of them known, in every order of adding them, and give each the average of what it adds. Those
are **Shapley's values**, from a paper of 1953 on games. They add up to the whole answer, and two
things that always do the same get the same.

There are $2^M$ sets of $M$ things, so one cannot ask about all. Here are three shortcuts:

- **Shapley sampling**, from before the paper: take some random orders.
- **LIME**, also from before: ask about random sets, and fit a straight line through the answers.
  Sets near the full one count more.
- **Kernel SHAP**, the paper's: the same line, but with the weights for which it gives Shapley's
  values. The smallest and the largest sets count most.

A thing that is not known has its average value, or black for a pixel.

Below are the two stories that the paper told to people. A patient's sickness score is 5 with fever
or a cough, but 2 with both. And three men earn as many dollars as the best of them has right
answers. What is each to be credited with?

## Four ways to share out the credit

<sub>**kind** python</sub>

```python
# @name Four ways to share out the credit
from math import factorial
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LassoLarsIC

# In all of these a *game* takes rows of 0s and 1s, one column for each feature, and says what the
# model answers when only the features with a 1 are known.


def exactly(game, count):
    """Shapley's values: what each feature adds, averaged over every order of adding them. It asks
    the game about every set of features, so it is for a few only."""
    sets = (np.arange(2**count)[:, None] >> np.arange(count)) & 1
    worth, sizes = game(sets), sets.sum(axis=1)
    share = np.array(
        [factorial(s) * factorial(count - s - 1) / factorial(count) for s in range(count)]
    )
    values = np.empty(count)
    for feature in range(count):
        without = np.flatnonzero(sets[:, feature] == 0)
        gains = worth[without + 2**feature] - worth[without]
        values[feature] = (share[sizes[without]] * gains).sum()
    return values


def by_sampling(game, count, runs, draw):
    """Shapley sampling: for each feature in turn, add it in random orders and average what it
    adds. Each try runs the model twice."""
    tries = max(1, runs // (2 * count))
    place = draw.random((tries, count, count)).argsort(axis=2).argsort(axis=2)
    own = np.arange(count)
    before = place < place[:, own, own][:, :, None]
    after = before.copy()
    after[:, own, own] = True
    worth = game(np.concatenate([after, before]).reshape(-1, count).astype(int))
    worth = worth.reshape(2, tries, count)
    return (worth[0] - worth[1]).mean(axis=0)


def kernel_sets(count, runs, draw):
    """Sets to ask about, drawn as often as the paper's kernel weighs them: the smallest and the
    largest sets most. Each set comes with its opposite."""
    sizes = np.arange(1, count)
    weight = (count - 1) / (sizes * (count - sizes))
    drawn = draw.choice(sizes, runs // 2, p=weight / weight.sum())
    sets = (draw.random((runs // 2, count)).argsort(axis=1).argsort(axis=1) < drawn[:, None]) * 1
    return np.concatenate([sets, 1 - sets])


def fit_line(sets, worth, none, full):
    """Least squares, with the values made to add up to what the whole answer differs from none."""
    last = sets[:, -1:]
    left = sets[:, :-1] - last
    right = worth - none - last[:, 0] * (full - none)
    values = np.linalg.lstsq(left, right, rcond=None)[0]
    return np.append(values, full - none - values.sum())


def kernel_shap(game, count, runs, draw, few=False):
    """Kernel SHAP. With `few`, a lasso first picks the features that matter, as in the paper, and
    the line is then fitted to those alone."""
    sets = kernel_sets(count, runs - 2, draw)
    none, full = game(np.array([[0] * count, [1] * count]))
    worth = game(sets)
    if not few:
        return fit_line(sets, worth, none, full)
    picked = np.flatnonzero(LassoLarsIC("bic", max_iter=30).fit(sets, worth).coef_)
    values = np.zeros(count)
    if len(picked):
        values[picked] = fit_line(sets[:, picked], worth, none, full)
    return values


def lime(game, count, runs, draw, few=False):
    """LIME as its authors' code does it for pictures: each feature is known or not by a coin toss,
    sets that point the same way as the full one weigh more, and a ridge keeps the values small.
    These settings also give the LIME bars of the paper's figure 4. With `few`, it first picks
    features by the same lasso as `kernel_shap`."""
    sets = draw.integers(0, 2, (runs, count))
    sets[0] = 1
    away = 1 - np.sqrt(sets.sum(axis=1) / count)
    weight = np.sqrt(np.exp(-(away**2) / 0.25**2))
    worth = game(sets)
    middle = np.average(sets, axis=0, weights=weight), np.average(worth, weights=weight)
    left = (sets - middle[0]) * np.sqrt(weight)[:, None]
    right = (worth - middle[1]) * np.sqrt(weight)
    picked = np.arange(count)
    if few:
        picked = np.flatnonzero(LassoLarsIC("bic", max_iter=30).fit(left, right).coef_)
    left, values = left[:, picked], np.zeros(count)
    values[picked] = np.linalg.solve(left.T @ left + np.eye(len(picked)), left.T @ right)
    return values


def all_to_the_largest(given):
    """How the first DeepLIFT goes back through a maximum of numbers that could have been 0."""
    return np.where(np.arange(len(given)) == np.argmax(given), np.max(given), 0)


def fever_and_cough(sets):
    """The paper's first story. The third symptom, congestion, never counts."""
    both = sets[:, 0] + sets[:, 1]
    return np.array([0.0, 5.0, 2.0])[both]


RIGHT = np.array([5.0, 4.0, 0.0])


def most_right(sets):
    """The second: three men share what the best of them earned for his right answers."""
    return (sets * RIGHT).max(axis=1)


draw = np.random.default_rng(0)
stories = pd.DataFrame(
    [
        {"story": story, "who says": who, **dict(zip("123", values, strict=True))}
        for story, game, people in (
            ("fever and cough, score 2", fever_and_cough, (1, 1, 0)),
            ("three men, 5 dollars", most_right, (3, 2, 0)),
        )
        for who, values in (
            ("people, most often (the paper's figure 4)", people),
            ("Shapley's values, exactly", exactly(game, 3)),
            ("Kernel SHAP", kernel_shap(game, 3, 1000, draw)),
            ("LIME", lime(game, 3, 5000, draw)),
        )
    ]
    + [
        {"story": "three men, 5 dollars", "who says": "first DeepLIFT"}
        | dict(zip("123", all_to_the_largest(RIGHT), strict=True))
    ]
)
stories.round(2)
```

**Output**

| story | who says | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| fever and cough, score 2 | people, most often (the paper's figure 4) | 1 | 1 | 0 |
| fever and cough, score 2 | Shapley's values, exactly | 1 | 1 | 0 |
| fever and cough, score 2 | Kernel SHAP | 1 | 1 | -0 |
| fever and cough, score 2 | LIME | -1.02 | -1.08 | -0.05 |
| three men, 5 dollars | people, most often (the paper's figure 4) | 3 | 2 | 0 |
| three men, 5 dollars | Shapley's values, exactly | 3 | 2 | 0 |
| three men, 5 dollars | Kernel SHAP | 3 | 2 | -0 |
| three men, 5 dollars | LIME | 1.91 | 0.94 | -0.04 |
| three men, 5 dollars | first DeepLIFT | 5 | 0 | 0 |

## Fewer questions for the same answer?

Two small trees, as in the paper: one uses all of its 10 columns, one only 3 of 100. They are small
enough to work out the true values. Then each method gets 200 to 1,000 runs of the model, 50 times
over for each of 20 rows. The error is how far off each column is, added up, as a share of all
credit. LIME gets one more try, with the lasso that Kernel SHAP uses to pick columns.

## Two trees, and how near each method comes

<sub>**kind** python</sub>

```python
# @name Two trees, and how near each method comes
# @timeout 3600
from joblib import Parallel, delayed
from sklearn.tree import DecisionTreeRegressor

RUNS = (200, 400, 600, 800, 1000)
ROWS, REPEATS = 20, 50


def grow(count, used, seed=0):
    """A tree taught on made-up rows. The answer depends on the first `used` columns, in pairs, so
    that what one of them adds depends on the others."""
    draw = np.random.default_rng(seed)
    x = draw.random((4000, count))
    some = x[:, :used]
    y = (some * np.roll(some, 1, axis=1) > 0.3) @ np.linspace(1, 2, used)
    tree = DecisionTreeRegressor(max_leaf_nodes=150 if used > 3 else 12, random_state=0).fit(x, y)
    return tree, x.mean(axis=0), draw.random((ROWS, count))


def game_of(tree, typical, row):
    """A feature that is not known has its average value, as in the paper's equation 12."""
    return lambda sets: tree.predict(np.where(sets == 1, row, typical))


def true_values(tree, typical, row):
    """Exact, over the columns that the tree looks at. The others get nothing."""
    seen = np.unique(tree.tree_.feature[tree.tree_.feature >= 0])

    def game(sets):
        whole = np.zeros((len(sets), len(row)), int)
        whole[:, seen] = sets
        return game_of(tree, typical, row)(whole)

    values = np.zeros(len(row))
    values[seen] = exactly(game, len(seen))
    return values


METHODS = {
    "Kernel SHAP": lambda *given: kernel_shap(*given, few=True),
    "Kernel SHAP, no lasso": kernel_shap,
    "Shapley sampling": by_sampling,
    "LIME": lime,
    "LIME, with the lasso": lambda *given: lime(*given, few=True),
}
TREES = {"all 10 columns": grow(10, 10), "3 of 100 columns": grow(100, 3)}


def one_row(name, number):
    tree, typical, rows = TREES[name]
    row = rows[number]
    true, game = true_values(tree, typical, row), game_of(tree, typical, row)
    draw = np.random.default_rng([number, len(row)])
    return [
        {
            "tree": name,
            "row": number,
            "method": method,
            "runs": runs,
            "error": np.mean(
                [np.abs(work(game, len(row), runs, draw) - true).sum() for _ in range(REPEATS)]
            ),
            "size": np.abs(true).sum(),
        }
        for method, work in METHODS.items()
        for runs in RUNS
    ]


parts = Parallel(4)(delayed(one_row)(name, row) for name in TREES for row in range(ROWS))
errors = pd.DataFrame([line for part in parts for line in part])
# The error as a share of all the credit that there is to give.
near = errors.groupby(["tree", "method", "runs"], sort=False)[["error", "size"]].mean()
near = 100 * near["error"] / near["size"]
near.unstack("runs").round(1).reset_index()
```

**Output**

| tree | method | 200 | 400 | 600 | 800 | 1000 |
| --- | --- | --- | --- | --- | --- | --- |
| all 10 columns | Kernel SHAP | 15.9 | 11.2 | 9.1 | 8 | 7.1 |
| all 10 columns | Kernel SHAP, no lasso | 15.4 | 10.8 | 8.7 | 7.5 | 6.7 |
| all 10 columns | Shapley sampling | 32.5 | 22.5 | 18.6 | 15.8 | 14.3 |
| all 10 columns | LIME | 32.7 | 29.8 | 28.6 | 27.9 | 27.6 |
| all 10 columns | LIME, with the lasso | 31.1 | 28.4 | 27.4 | 27 | 26.6 |
| 3 of 100 columns | Kernel SHAP | 4.3 | 2.5 | 1.9 | 1.7 | 1.4 |
| 3 of 100 columns | Kernel SHAP, no lasso | 606.5 | 40.8 | 29.7 | 24.6 | 21.2 |
| 3 of 100 columns | Shapley sampling | 62 | 35.7 | 32.3 | 25.3 | 24.1 |
| 3 of 100 columns | LIME | 215.3 | 133.4 | 105.3 | 90 | 79.9 |
| 3 of 100 columns | LIME, with the lasso | 14.6 | 9.7 | 8.1 | 7.2 | 7 |

## How near, for how many runs

<sub>**kind** python</sub>

```python
# @name How near, for how many runs
import matplotlib.pyplot as plt

COLORS = {
    "Kernel SHAP": "C0",
    "Kernel SHAP, no lasso": "C2",
    "Shapley sampling": "C1",
    "LIME": "C3",
    "LIME, with the lasso": "C4",
}


def draw_near():
    plt.style.use("strata")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    for ax, name in zip(axes, TREES, strict=True):
        for method, color in COLORS.items():
            ax.plot(RUNS, near[name, method], "o-", ms=4, color=color, label=method)
        ax.set(title=f"A tree that uses {name}", xlabel="runs of the model", ylim=0)
    axes[0].set_ylabel("error, % of all credit")
    axes[1].set_ylim(0, 160)
    axes[1].legend()
    return fig


draw_near()
```

![cell output](results/1.png)

```text title="stderr"
<cell figures>:18: PerformanceWarning: indexing past lexsort depth may impact performance.
  ax.plot(RUNS, near[name, method], "o-", ms=4, color=color, label=method)
```

## Next to the authors' own library

<sub>**kind** python</sub>

```python
# @name Next to the authors' own library
import shap


def next_to_library(name):
    """The library's exact way for trees, with the same single reference, and its Kernel SHAP."""
    tree, typical, rows = TREES[name]
    ours = np.array([true_values(tree, typical, row) for row in rows])
    for_trees = shap.TreeExplainer(tree, typical[None], feature_perturbation="interventional")
    began = perf_counter()
    theirs = for_trees.shap_values(rows, check_additivity=False)
    exact_time = (perf_counter() - began) / len(rows)
    began = perf_counter()
    for row in rows:
        kernel_shap(game_of(tree, typical, row), len(row), 1000, np.random.default_rng(0), few=True)
    return {
        "tree": name,
        "largest difference from ours": np.abs(theirs - ours).max(),
        "library, exact, ms a row": 1000 * exact_time,
        "our Kernel SHAP with 1,000 runs, ms a row": 1000 * (perf_counter() - began) / len(rows),
    }


library = pd.DataFrame([next_to_library(name) for name in TREES])
library
```

**Output**

| tree | largest difference from ours | library, exact, ms a row | our Kernel SHAP with 1,000 runs, ms a row |
| --- | --- | --- | --- |
| all 10 columns | 8.064e-07 | 0.003095 | 7.657 |
| 3 of 100 columns | 2.881e-07 | 0.001962 | 463.9 |

## Turn an 8 into a 3

Which pixels make this an 8 and not a 3? Ask each method, make the ones it names black, a fifth of
the picture at most, and see how far the network changes its mind. A better explanation changes it
more.

Kernel SHAP and LIME ask the network 50,000 questions for each picture. **DeepLIFT** goes back
through it once, and shares out what each layer changed against a black picture. Its later version
averages two orders at the dense layer, which brings it nearer to Shapley's values. Three networks
of the paper's shape learn to read digits here, since the paper's own is not at hand.

## Read the digits

<sub>**kind** python</sub>

```python
# @name Read the digits
# @fetch digits_train https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz
# @fetch digits_train_labels https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz
# @fetch digits_test https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz
# @fetch digits_test_labels https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz
import gzip


def numbers(path, header):
    return np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8, offset=header)


def read_digits(images, labels):
    """Pictures of 28 by 28 pixels, from 0, black, to 1."""
    pictures = (numbers(images, 16).reshape(-1, 28, 28, 1) / 255).astype("f4")
    return pictures, numbers(labels, 8).astype(int)


digits = {
    "learn": read_digits(digits_train, digits_train_labels),
    "test": read_digits(digits_test, digits_test_labels),
}
pd.DataFrame([{"part": part, "digits": len(y)} for part, (_, y) in digits.items()])
```

**Output**

| part | digits |
| --- | --- |
| learn | 60000 |
| test | 10000 |

## Three networks that read digits

<sub>**kind** python</sub>

```python
# @name Three networks that read digits
# @timeout 1800
from functools import partial

import jax
import jax.numpy as jnp

# Two layers that look at 4 by 4 pixels at a time and halve the picture, then two dense ones.
LAYERS = ((4, 4, 1, 32), (4, 4, 32, 64), (1600, 128), (128, 10))


def through(weights, x):
    """What a layer does to its input, before its shift and its bend."""
    if weights.ndim == 4:
        sides = ("NHWC", "HWIO", "NHWC")
        return jax.lax.conv_general_dilated(x, weights, (2, 2), "VALID", dimension_numbers=sides)
    return x.reshape(len(x), -1) @ weights


def steps_through(net, x):
    """What goes into each layer, and what each gives before its bend."""
    into, given = [x], []
    for weights, shift in net:
        given.append(through(weights, into[-1]) + shift)
        into.append(jax.nn.relu(given[-1]))
    return into[:-1], given


def scores(net, x):
    return steps_through(net, x)[1][-1]


@jax.jit
def one_step(net, mean, square, t, x, y):
    def loss(net):
        return -jax.nn.log_softmax(scores(net, x))[jnp.arange(len(y)), y].mean()

    slope = jax.grad(loss)(net)
    mean = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, mean, slope)
    square = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g**2, square, slope)
    size = 0.001 * jnp.sqrt(1 - 0.999**t) / (1 - 0.9**t)
    net = jax.tree.map(lambda w, m, v: w - size * m / (jnp.sqrt(v) + 1e-8), net, mean, square)
    return net, mean, square


def teach(seed=0, steps=3000, batch=128):
    """Learn to read digits with Adam."""
    keys = jax.random.split(jax.random.key(seed), len(LAYERS))
    net = [
        ((2 / np.prod(s[:-1])) ** 0.5 * jax.random.normal(k, s), jnp.zeros(s[-1]))
        for k, s in zip(keys, LAYERS, strict=True)
    ]
    mean = square = jax.tree.map(jnp.zeros_like, net)
    x, y = digits["learn"]
    draw = np.random.default_rng(seed)
    for t in range(1, steps + 1):
        some = draw.integers(0, len(y), batch)
        net, mean, square = one_step(net, mean, square, float(t), x[some], y[some])
    return net


networks = [teach(seed) for seed in range(3)]
x, y = digits["test"]
pd.DataFrame(
    [
        {
            "network": number,
            "new digits right, %": 100 * float((scores(net, x).argmax(axis=1) == y).mean()),
        }
        for number, net in enumerate(networks, 1)
    ]
).round(2)
```

**Output**

| network | new digits right, % |
| --- | --- |
| 1 | 98.97 |
| 2 | 99.06 |
| 3 | 98.77 |

## DeepLIFT, before and after

<sub>**kind** python</sub>

```python
# @name DeepLIFT, before and after
def per(change, by):
    """One change for each unit of another, and 0 where there is none."""
    return jnp.where(jnp.abs(by) > 1e-7, change / jnp.where(by == 0, 1, by), 0)


@partial(jax.jit, static_argnames="nearer")
def deeplift(net, x, goal, nearer):
    """The credit of each pixel for a mix `goal` of the ten scores, against a black picture. It goes
    back through the network once, and shares each layer's change among its inputs. `nearer` is the
    later version, which at the dense layer averages two orders, as Shapley's values do."""
    into, given = steps_through(net, x)
    into_black, given_black = steps_through(net, jnp.zeros_like(x))
    worth = jnp.broadcast_to(net[-1][0] @ goal, (len(x), 128))
    for depth in (2, 1, 0):
        weights = net[depth][0]
        before, black = into[depth], into_black[depth]
        z, z_black = given[depth], given_black[depth]
        bend = jax.nn.relu
        if depth == 2 and nearer:
            part = (before - black).reshape(len(x), -1)[:, :, None] * weights
            up, down = jnp.maximum(part, 0).sum(axis=1), jnp.minimum(part, 0).sum(axis=1)
            rise = (bend(z_black + up) - bend(z_black) + bend(z) - bend(z_black + down)) / 2
            fall = (bend(z_black + down) - bend(z_black) + bend(z) - bend(z_black + up)) / 2
            for_up, for_down = worth * per(rise, up), worth * per(fall, down)
            chosen = jnp.where(part > 0, for_up[:, None], for_down[:, None])
            worth = (weights * chosen).sum(axis=2).reshape(before.shape)
        else:
            worth = worth * per(bend(z) - bend(z_black), z - z_black)
            back = jax.vjp(lambda a, w=weights: through(w, a), before)[1]
            worth = back(worth)[0]
    return worth * x


@jax.jit
def lean(net, x):
    """How much more a network leans to 8 than to 3: the log of the odds between them."""
    both = scores(net, x)
    return both[:, 8] - both[:, 3]


GOAL = jnp.zeros(10).at[8].set(1).at[3].set(-1)
eights = x[np.random.default_rng(1).choice(np.flatnonzero(y == 8), 20, replace=False)]
quick = {
    name: np.array([deeplift(net, eights, GOAL, nearer) for net in networks])
    for name, nearer in (("first DeepLIFT", False), ("new DeepLIFT", True))
}
whole = np.array([lean(net, eights) - lean(net, jnp.zeros_like(eights)) for net in networks])
pd.DataFrame(
    [
        {
            "method": name,
            "the credit adds up to the whole, off by at most": float(
                np.abs(credit.sum((2, 3, 4)) - whole).max()
            ),
        }
        for name, credit in quick.items()
    ]
)
```

**Output**

| method | the credit adds up to the whole, off by at most |
| --- | --- |
| first DeepLIFT | 7.629e-06 |
| new DeepLIFT | 1.144e-05 |

## Kernel SHAP and LIME on twenty eights

<sub>**kind** python</sub>

```python
# @name Kernel SHAP and LIME on twenty eights
# @timeout 7200
ASKED = 50000


def credit_of(method, net, picture, draw):
    """Each pixel that is not black is a feature, and one that is not known is black."""
    lit = np.flatnonzero(picture.ravel())

    def game(sets):
        worth = []
        for start in range(0, len(sets), 2000):
            some = np.zeros((2000, 784), "f4")
            part = sets[start : start + 2000]
            some[: len(part), lit] = part * picture.ravel()[lit]
            worth.append(np.asarray(lean(net, some.reshape(-1, 28, 28, 1)))[: len(part)])
        return np.concatenate(worth).astype(float)

    credit = np.zeros(784)
    credit[lit] = method(game, len(lit), ASKED, draw)
    return credit.reshape(28, 28, 1)


slow, seconds = {}, {}
for name, method in (("Kernel SHAP", kernel_shap), ("LIME", lime)):
    began = perf_counter()
    slow[name] = np.array(
        [
            [credit_of(method, net, one, np.random.default_rng(n)) for n, one in enumerate(eights)]
            for net in networks
        ]
    )
    seconds[name] = (perf_counter() - began) / len(eights) / len(networks)
for name, nearer in (("first DeepLIFT", False), ("new DeepLIFT", True)):
    jax.block_until_ready(deeplift(networks[0], eights[:1], GOAL, nearer))  # The first compiles it.
    began = perf_counter()
    for _ in range(20):
        jax.block_until_ready(deeplift(networks[0], eights[:1], GOAL, nearer))
    seconds[name] = (perf_counter() - began) / 20
pd.DataFrame([{"method": name, "seconds a picture": s} for name, s in seconds.items()]).round(4)
```

**Output**

| method | seconds a picture |
| --- | --- |
| Kernel SHAP | 7.994 |
| LIME | 1.804 |
| first DeepLIFT | 0.0007 |
| new DeepLIFT | 0.0013 |

## Turn an 8 into a 3

<sub>**kind** python</sub>

```python
# @name Turn an 8 into a 3
FIFTH = 784 // 5


def named(credit):
    """The pixels that speak most for 8 and against 3, a fifth of the picture at most."""
    order = (-credit.reshape(*credit.shape[:2], -1)).argsort(axis=2)
    return (order.argsort(axis=2).reshape(credit.shape) < FIFTH) & (credit > 0)


def after_masking(credit):
    """Make those pixels black, and see how far the network's leaning moves."""
    left = np.where(named(credit), 0, eights).astype("f4")
    moves = [lean(net, eights) - lean(net, some) for net, some in zip(networks, left, strict=True)]
    return left, np.array(moves)


# By chance, as many pixels of each digit as Kernel SHAP names.
luck = np.random.default_rng(5).random((len(networks), *eights.shape)) * (eights > 0)
by_luck = (-luck.reshape(*luck.shape[:2], -1)).argsort(axis=2).argsort(axis=2).reshape(luck.shape)
luck *= by_luck < named(slow["Kernel SHAP"]).sum(axis=(2, 3, 4), keepdims=True)
slope = np.array(
    [jax.grad(lambda p, net=net: lean(net, p).sum())(jnp.array(eights)) for net in networks]
)
slope = slope * eights
credits = quick | slow | {"slope times pixel": slope, "pixels by chance": luck}
moved = pd.DataFrame({name: after_masking(c)[1].ravel() for name, c in credits.items()})
number = np.repeat([1, 2, 3], len(eights))
alike = {
    name: np.mean(
        [
            np.corrcoef(a[lit], b[lit])[0, 1]
            for sure, other in zip(slow["Kernel SHAP"], credit, strict=True)
            for a, b, lit in zip(sure, other, eights > 0, strict=True)
        ]
    )
    for name, credit in credits.items()
}
pd.DataFrame(
    [
        {
            "method": name,
            "pixels masked": named(credits[name]).sum(axis=(2, 3, 4)).mean(),
            "log-odds move by": moved[name].mean(),
            **{f"network {n}": by for n, by in moved[name].groupby(number).mean().items()},
            "correlation with Kernel SHAP": alike[name],
        }
        for name in credits
    ]
).round(3)
```

**Output**

| method | pixels masked | log-odds move by | network 1 | network 2 | network 3 | correlation with Kernel SHAP |
| --- | --- | --- | --- | --- | --- | --- |
| first DeepLIFT | 98.52 | 28.24 | 26.3 | 29 | 29.42 | 0.866 |
| new DeepLIFT | 101.8 | 28.44 | 26.08 | 29.9 | 29.33 | 0.863 |
| Kernel SHAP | 100.4 | 32.54 | 29.48 | 34.69 | 33.46 | 1 |
| LIME | 99.18 | 32.1 | 29.41 | 33.59 | 33.31 | 0.989 |
| slope times pixel | 96.83 | 27.84 | 25.8 | 29.03 | 28.71 | 0.83 |
| pixels by chance | 100.4 | 12.77 | 12.11 | 12.71 | 13.5 | -0.004 |

## What each would take away

<sub>**kind** python</sub>

```python
# @name What each would take away
def draw_masks(number=0):
    plt.style.use("strata")
    shown = ("first DeepLIFT", "new DeepLIFT", "Kernel SHAP", "LIME")
    fig, axes = plt.subplots(2, 5, figsize=(11, 4.6), layout="constrained")
    for line in axes:
        line[0].imshow(eights[number], cmap="gray_r")
    axes[0, 0].set_title("the digit", fontsize=9)
    axes[1, 0].set_visible(False)
    for column, name in enumerate(shown, 1):
        credit = credits[name][0, number]
        most = np.abs(credit).max()
        axes[0, column].imshow(credit, cmap="RdBu_r", vmin=-most, vmax=most)
        axes[0, column].set_title(name, fontsize=9)
        left, by = after_masking(credits[name])
        axes[1, column].imshow(left[0, number], cmap="gray_r")
        axes[1, column].set_title(f"masked, moves by {by[0, number]:.1f}", fontsize=9)
    for ax in axes.flat:
        ax.set_axis_off()
    return fig


draw_masks()
```

![cell output](results/2.png)

## Credit for a maximum

Networks often take the largest of some numbers. For that, Shapley's values can be found by
counting, without trying a single set.

## Credit for a maximum

<sub>**kind** python</sub>

```python
# @name Credit for a maximum
def max_shap(x, black):
    """Shapley's values for the largest of a list, when an input that is not known has the value
    `black`. At each height, the answer stays below it only if every input that reaches it alone
    when known is unknown, and every one that reaches it alone when unknown is known. Who is to
    thank for that is a matter of counting, so no sets have to be tried."""
    values = np.zeros(len(x))
    levels = np.unique(np.concatenate([x, black]))
    for low, high in zip(levels, levels[1:], strict=False):
        when_known, when_not = x >= high, black >= high
        if (when_known & when_not).any():
            continue  # One of them is always this high.
        a, b = int(when_known.sum()), int(when_not.sum())
        whole = factorial(a + b)
        if a:
            values[when_known] += (high - low) * factorial(a - 1) * factorial(b) / whole
        if b:
            values[when_not] -= (high - low) * factorial(a) * factorial(b - 1) / whole
    return values


def timed(work, *given):
    """The answer, and the shortest of five times in milliseconds."""
    took = []
    for _ in range(5):
        began = perf_counter()
        answer = work(*given)
        took.append(perf_counter() - began)
    return answer, 1000 * min(took)


rows = []
for count in (3, 5, 8, 10, 12, 15):
    draw = np.random.default_rng(count)
    x, black = draw.normal(size=(2, count))
    fast, quick_time = timed(max_shap, x, black)
    sure, slow_time = timed(
        exactly, lambda sets, x=x, black=black: np.where(sets == 1, x, black).max(axis=1), count
    )
    rows.append(
        {
            "inputs": count,
            "largest difference": np.abs(fast - sure).max(),
            "Max SHAP, ms": quick_time,
            "every set, ms": slow_time,
        }
    )
largest = pd.DataFrame(rows)
largest
```

**Output**

| inputs | largest difference | Max SHAP, ms | every set, ms |
| --- | --- | --- | --- |
| 3 | 2.22e-16 | 0.04781 | 0.03787 |
| 5 | 0 | 0.04777 | 0.05166 |
| 8 | 6.939e-18 | 0.09578 | 0.08758 |
| 10 | 2.776e-17 | 0.07621 | 0.2665 |
| 12 | 1.11e-16 | 0.09983 | 1.03 |
| 15 | 1.388e-17 | 0.09438 | 12.14 |

## When columns go together

By the paper's definition, what is not known is filled in to fit what is known. In practice SHAP
fills it in from any other row, as if columns had nothing to do with each other. The paper says so
(its equation 11), and most tools do it. Does it matter?

Here a model for how diabetes goes on, taught on 442 patients with ten columns, is explained both
ways for 40 of them. To fill in by the definition, the columns are taken to follow a bell curve
together, as [Aas and others](https://arxiv.org/abs/1903.10464) do.

## Columns that go together

<sub>**kind** python</sub>

```python
# @name Columns that go together
# @timeout 3600
from sklearn.datasets import load_diabetes
from sklearn.ensemble import HistGradientBoostingRegressor

table, sick = load_diabetes(return_X_y=True, as_frame=True)
names = list(table.columns)
known = table.to_numpy()
forest = HistGradientBoostingRegressor(max_iter=60, max_leaf_nodes=8, random_state=0).fit(
    known, sick
)
average, spread = known.mean(axis=0), np.cov(known.T)
EVERY_SET = (np.arange(1024)[:, None] >> np.arange(10)) & 1


def both_ways(row, seed, draws=1000):
    """Shapley's values by the definition, where the columns that are not known are drawn to fit
    those that are, and as SHAP does it in practice, where they are drawn from any other row. To
    draw a fit, the table is taken to be bell-shaped, as Aas and others (2021) do."""
    draw = np.random.default_rng(seed)
    fresh = draw.multivariate_normal(average, spread, draws)
    fitting, any_row = [], []
    for one in EVERY_SET == 1:
        any_row.append(np.where(one, row, known))
        filled = np.where(one, row, fresh)
        if one.any() and not one.all():
            lean_on = np.linalg.solve(spread[np.ix_(one, one)], spread[np.ix_(one, ~one)])
            filled[:, ~one] += (row[one] - fresh[:, one]) @ lean_on
        fitting.append(filled)
    worth = {
        name: forest.predict(np.concatenate(parts)).reshape(1024, -1).mean(axis=1)
        for name, parts in (("by the definition", fitting), ("in practice", any_row))
    }
    return {name: exactly(lambda sets, w=w: w, 10) for name, w in worth.items()}


chosen = np.random.default_rng(3).choice(len(known), 40, replace=False)
both, again = (Parallel(4)(delayed(both_ways)(known[n], s) for n in chosen) for s in (0, 1))
defined, practised = (np.array([b[k] for b in both]) for k in both[0])
# How far two runs of the definition are apart, since its draws are made by chance. Credit that moves
# from one column to another is counted once.
twice = np.array([b["by the definition"] for b in again])
twice_apart = np.abs(defined - twice).sum() / np.abs(defined).sum() / 2
same_first = (np.abs(defined).argmax(axis=1) == np.abs(practised).argmax(axis=1)).mean()
apart = np.abs(defined - practised).sum() / np.abs(practised).sum() / 2
print(f"By luck of the draws alone, {100 * twice_apart:.0f}% of the credit would move.")
pd.DataFrame(
    {
        "column": names,
        "credit by the definition": np.abs(defined).mean(axis=0),
        "credit in practice": np.abs(practised).mean(axis=0),
    }
).round(1)
```

**Output**

| column | credit by the definition | credit in practice |
| --- | --- | --- |
| age | 5.2 | 3.4 |
| sex | 5.3 | 8.8 |
| bmi | 20.8 | 18.5 |
| bp | 13.7 | 9.2 |
| s1 | 3.6 | 3.5 |
| s2 | 2.9 | 3.9 |
| s3 | 8.1 | 6.1 |
| s4 | 8.5 | 4.1 |
| s5 | 18.2 | 23.3 |
| s6 | 9.2 | 4.8 |

```text title="stdout"
By luck of the draws alone, 2% of the credit would move.
```

## A column that the model never looks at

<sub>**kind** python</sub>

```python
# @name A column that the model never looks at
def twins(alike):
    """The model returns its first column and ignores the second, which goes along with it with a
    correlation of `alike`. Both columns of the row to explain are 1."""
    guess = np.array(
        [0.0, 1.0, alike, 1.0]
    )  # The first column's average: given none, 1st, 2nd, both.
    return exactly(lambda sets: guess, 2), exactly(lambda sets: sets[:, 0] * 1.0, 2)


pd.DataFrame(
    [
        {
            "correlation": alike,
            "used column, by the definition": given[0],
            "ignored column, by the definition": given[1],
            "used column, in practice": practice[0],
            "ignored column, in practice": practice[1],
        }
        for alike in (0.0, 0.5, 0.9, 1.0)
        for given, practice in [twins(alike)]
    ]
)
```

**Output**

| correlation | used column, by the definition | ignored column, by the definition | used column, in practice | ignored column, in practice |
| --- | --- | --- | --- | --- |
| 0 | 1 | 0 | 1 | 0 |
| 0.5 | 0.75 | 0.25 | 1 | 0 |
| 0.9 | 0.55 | 0.45 | 1 | 0 |
| 1 | 0.5 | 0.5 | 1 | 0 |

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


def ahead(better, worse):
    """How much more one way of masking moves the log-odds than another on the same pictures, and
    the standard error of that. The three networks see the same eights, so they are averaged."""
    gap = (moved[better] - moved[worse]).groupby(np.arange(len(moved)) % len(eights)).mean()
    return gap.mean(), gap.std() / len(gap) ** 0.5


PAIRS = (
    ("Kernel SHAP", "first DeepLIFT"),
    ("Kernel SHAP", "LIME"),
    ("new DeepLIFT", "first DeepLIFT"),
)
gaps = {pair: ahead(*pair) for pair in PAIRS}
told = stories.set_index(["story", "who says"])[["1", "2", "3"]].astype(float)
people = told.xs("people, most often (the paper's figure 4)", level="who says")
off = {
    who: (told.xs(who, level="who says") - people).abs().max(axis=1).dropna()
    for who in ("Kernel SHAP", "LIME", "first DeepLIFT")
}
faster = seconds["Kernel SHAP"] / seconds["new DeepLIFT"]


def at(method, runs=1000):
    return " and ".join(f"{near[name, method, runs]:.0f}%" for name in TREES)


claims = pd.DataFrame(
    [
        (
            "Kernel SHAP comes near the true values with fewer runs of the model than Shapley "
            "sampling",
            f"off after 200 runs by {at('Kernel SHAP', 200)} of all credit, sampling by "
            f"{at('Shapley sampling', 200)}; after 1,000 by {at('Kernel SHAP')} and "
            f"{at('Shapley sampling')}",
            word(
                near[name, "Kernel SHAP", runs] < near[name, "Shapley sampling", runs]
                for name in TREES
                for runs in RUNS
            ),
        ),
        (
            "LIME's values differ from Shapley's, and more runs do not mend that",
            f"off after 200 runs by {at('LIME', 200)}, after 1,000 by {at('LIME')}",
            word(
                [near[name, "LIME", 1000] >= 2 * near[name, "Kernel SHAP", 1000] for name in TREES]
                + [near[name, "LIME", 1000] >= 0.8 * near[name, "LIME", 200] for name in TREES]
            ),
        ),
        (
            "SHAP gives the credit that people give, and LIME and DeepLIFT do not",
            "farthest from the people's most common answer: "
            + ", ".join(f"{who} {away.max():.2f}" for who, away in off.items()),
            word(
                [off["Kernel SHAP"].max() <= 0.05]
                + [away.min() > 0.5 for who, away in off.items() if who != "Kernel SHAP"]
            ),
        ),
        (
            "SHAP finds the pixels that turn an 8 into a 3 best, and DeepLIFT does better when it "
            "is brought nearer to SHAP",
            "the log-odds move by "
            + ", ".join(
                f"{moved[name].mean():.1f} ({name})"
                for name in ("Kernel SHAP", "new DeepLIFT", "LIME", "first DeepLIFT")
            )
            + "; ahead by "
            + ", ".join(
                f"{mean:.2f} ({a} over {b}, standard error {error:.2f})"
                for (a, b), (mean, error) in gaps.items()
            ),
            word(mean > 2 * error for mean, error in gaps.values()),
        ),
        (
            "Going back through a network once is a fast stand-in for its SHAP values",
            f"correlation with Kernel SHAP {alike['new DeepLIFT']:.2f}, and {faster:,.0f} times as "
            "fast",
            word([alike["new DeepLIFT"] > 0.8, faster >= 100]),
        ),
        (
            "Max SHAP is exact for a maximum, and fast",
            f"off by {largest['largest difference'].max():.0e} at most; with 15 inputs "
            f"{largest['Max SHAP, ms'].iloc[-1]:.2f} ms, where trying every set takes "
            f"{largest['every set, ms'].iloc[-1]:.0f}",
            word(
                [
                    largest["largest difference"].max() < 1e-9,
                    (largest["Max SHAP, ms"] < largest["every set, ms"])[
                        largest["inputs"] >= 10
                    ].all(),
                ]
            ),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
```

**Output**

| the paper says | here | verdict |
| --- | --- | --- |
| Kernel SHAP comes near the true values with fewer runs of the model than Shapley sampling | off after 200 runs by 16% and 4% of all credit, sampling by 32% and 62%; after 1,000 by 7% and 1% and 14% and 24% | holds |
| LIME's values differ from Shapley's, and more runs do not mend that | off after 200 runs by 33% and 215%, after 1,000 by 28% and 80% | in part |
| SHAP gives the credit that people give, and LIME and DeepLIFT do not | farthest from the people's most common answer: Kernel SHAP 0.00, LIME 2.08, first DeepLIFT 2.00 | holds |
| SHAP finds the pixels that turn an 8 into a 3 best, and DeepLIFT does better when it is brought nearer to SHAP | the log-odds move by 32.5 (Kernel SHAP), 28.4 (new DeepLIFT), 32.1 (LIME), 28.2 (first DeepLIFT); ahead by 4.30 (Kernel SHAP over first DeepLIFT, standard error 0.38), 0.44 (Kernel SHAP over LIME, standard error 0.15), 0.20 (new DeepLIFT over first DeepLIFT, standard error 0.33) | in part |
| Going back through a network once is a fast stand-in for its SHAP values | correlation with Kernel SHAP 0.86, and 6,078 times as fast | holds |
| Max SHAP is exact for a maximum, and fast | off by 2e-16 at most; with 15 inputs 0.09 ms, where trying every set takes 12 | holds |

## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. Four things were
settled later. None of them makes a verdict better for the paper:

- The paper's figure 3 is about one prediction, and repeats each estimate 200 times. Here there are
  20 predictions, and 50 estimates of each.
- LIME has settings, and the paper does not say which it used. The cosine distance with a width of
  0.25 gives the bars of its figure 4. LIME's own settings for tables do not.
- The paper's network for digits comes from someone else's code. Here three networks of its shape
  each explain 20 eights, so there are 60 pictures in place of 20.
- No people were asked. The paper's most common answers are taken from its figure 4.

That only Shapley's values have three good properties at once is a proof, and is not tested here.
A cell that says *not tested* is one where there was nothing simple to add.

## The main claims, tested

<sub>**kind** python</sub>

```python
# @name The main claims, tested
NOTHING = ("", "not tested")
WHERE = (
    "abstract; section 5.1; figure 3",
    "section 5.1; figure 3",
    "section 5.2; figure 4",
    "section 5.3; figure 5",
    "section 4.2",
    "section 4.2",
)
exact_library = library.set_index("tree")
BEYOND = {
    0: (
        "the authors' newer way for trees gives our exact values to "
        f"{exact_library['largest difference from ours'].max():.0e}, in "
        f"{1000 * exact_library['library, exact, ms a row'].max():.0f} millionths of a second",
        word([exact_library["largest difference from ours"].max() < 1e-6]),
    ),
    2: (
        "real data with columns that go together: the definition and what SHAP does in practice put "
        f"the same column first in {100 * same_first:.0f}% of rows; {100 * apart:.0f}% of the "
        "credit is on other columns",
        word([same_first >= 0.9]),
    ),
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
| Kernel SHAP comes near the true values with fewer runs of the model than Shapley sampling | abstract; section 5.1; figure 3 | off after 200 runs by 16% and 4% of all credit, sampling by 32% and 62%; after 1,000 by 7% and 1% and 14% and 24% | holds | the authors' newer way for trees gives our exact values to 8e-07, in 3 millionths of a second | holds |
| LIME's values differ from Shapley's, and more runs do not mend that | section 5.1; figure 3 | off after 200 runs by 33% and 215%, after 1,000 by 28% and 80% | in part |  | not tested |
| SHAP gives the credit that people give, and LIME and DeepLIFT do not | section 5.2; figure 4 | farthest from the people's most common answer: Kernel SHAP 0.00, LIME 2.08, first DeepLIFT 2.00 | holds | real data with columns that go together: the definition and what SHAP does in practice put the same column first in 60% of rows; 31% of the credit is on other columns | does not hold |
| SHAP finds the pixels that turn an 8 into a 3 best, and DeepLIFT does better when it is brought nearer to SHAP | section 5.3; figure 5 | the log-odds move by 32.5 (Kernel SHAP), 28.4 (new DeepLIFT), 32.1 (LIME), 28.2 (first DeepLIFT); ahead by 4.30 (Kernel SHAP over first DeepLIFT, standard error 0.38), 0.44 (Kernel SHAP over LIME, standard error 0.15), 0.20 (new DeepLIFT over first DeepLIFT, standard error 0.33) | in part |  | not tested |
| Going back through a network once is a fast stand-in for its SHAP values | section 4.2 | correlation with Kernel SHAP 0.86, and 6,078 times as fast | holds |  | not tested |
| Max SHAP is exact for a maximum, and fast | section 4.2 | off by 2e-16 at most; with 15 inputs 0.09 ms, where trying every set takes 12 | holds |  | not tested |

## Use it

- **Your own model.** Write a *game*: a function that takes rows of 0s and 1s and says what the
  model answers when only the things with a 1 are known. Give it to `kernel_shap`, with how many
  things there are, how many runs you can afford and a random generator. With
  dozens of things or more, add `few=True`. For up to about 15 things use `exactly`.
- **For trees, use the authors' library.** [`shap`](https://github.com/shap/shap) has an exact way
  for them that takes millionths of a second.
- **Say what "not known" means.** Black, the average, another row, or a fitting row are four
  different questions, and the answers differ.
- **If columns go together, be careful.** What SHAP gives in practice is what the model used, not
  what the column tells about the world.
- **Cite the paper** for the idea: Lundberg and Lee, *A Unified Approach to Interpreting Model
  Predictions*, NeurIPS 2017. Cite this notebook for the check.

*Data: [MNIST](https://ossci-datasets.s3.amazonaws.com/mnist/) of LeCun, Cortes and Burges, and the
diabetes table of Efron, Hastie, Johnstone and Tibshirani, which comes with scikit-learn.*
