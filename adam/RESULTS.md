# Adam, rebuilt

Diederik Kingma and Jimmy Ba, ICLR 2015 ([paper](https://arxiv.org/abs/1412.6980)).

Training a network means taking many small steps downhill, and a method decides how long each step
is. *Adam: A Method for Stochastic Optimization* gives every weight its own length, from running
means of its past gradients and of their squares. It became the usual choice for training neural
networks.

This notebook writes Adam and the four methods it was compared with in a few lines each, repeats
the paper's comparisons on its data, and then asks what the paper did not: how much of the
result comes from the way steps shrink over time, how forgiving each method is, and where Adam
goes wrong.

**What came out**

- On digits Adam matches a well-tuned SGD, and both leave AdaGrad behind, as the paper says. But
  that is owed to its rule that every method's steps shrink with time. AdaGrad shrinks its own, so
  they shrink twice. Let them shrink once, and AdaGrad matches Adam and gets there sooner.
- On film reviews Adam matches AdaGrad, but not by leaving SGD far behind. The paper's figure has
  SGD about 45% higher. Here, with its momentum and step size searched, it is 4% higher, and all
  three get 11.4% of new reviews wrong.
- On a network, Adam gains on AdaGrad and ties with it after 15 passes. The other three end at
  least 30% higher. The paper's figure runs for 200 passes, and most of Adam's lead comes later.
- The usual step size, 0.001, is within 3% of the best on the two simple problems. On the network
  a smaller one, 0.0003, ends 38% lower.
- Its other two claims that could be tested hold. Give each weight's gradient its own scale, and
  nothing changes, until gradients get about a million times smaller. And without its correction,
  the network that draws digits trains badly at three of five step sizes when beta2 is 0.9999.
- There is a simple convex problem on which Adam drifts to the worst point. That is known, and
  AMSGrad, the repair its finders proposed, does not.

The problem with the proof was found by
[Reddi, Kale and Kumar (2018)](https://arxiv.org/abs/1904.09237). That which method wins depends
on how they are tuned was shown by [Choi et al. (2019)](https://arxiv.org/abs/1910.05446) and
[Schmidt, Schneider and Hennig (2021)](https://arxiv.org/abs/2007.01547), on much larger
problems.

Press **Run All**. The first run downloads 53 MB. The rest takes about 26 minutes on four cores.

## Five ways to take a step

<sub>**kind** python</sub>

```python
# @name Five ways to take a step
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits


# Each changes the weights `w` in place, given their gradient `g`, what it remembers of earlier
# steps, the step size and the count of steps so far. Nothing else about training differs.
def sgd(w, g, memory, size, t, momentum=0.9):
    """Gradient descent with Nesterov's momentum."""
    v = memory.setdefault("v", np.zeros_like(w))
    v *= momentum
    v -= size * g
    w += momentum * v - size * g


def adagrad(w, g, memory, size, t, eps=1e-8):
    """Divide by the root of all squared gradients so far, summed."""
    total = memory.setdefault("total", np.zeros_like(w))
    total += g * g
    w -= size * g / (np.sqrt(total) + eps)


def rmsprop(w, g, memory, size, t, decay=0.9, eps=1e-8):
    """Divide by the root of a running mean of squared gradients."""
    mean = memory.setdefault("mean", np.zeros_like(w))
    mean += (1 - decay) * (g * g - mean)
    w -= size * g / (np.sqrt(mean) + eps)


def adadelta(w, g, memory, size, t, decay=0.95, eps=1e-6):
    """Also multiply by the root of a running mean of squared steps."""
    mean = memory.setdefault("mean", np.zeros_like(w))
    steps = memory.setdefault("steps", np.zeros_like(w))
    mean += (1 - decay) * (g * g - mean)
    step = g * np.sqrt((steps + eps) / (mean + eps))
    steps += (1 - decay) * (step * step - steps)
    w -= size * step


def adam(w, g, memory, size, t, beta1=0.9, beta2=0.999, eps=1e-8, correct=True):
    """The paper's algorithm 1: running means of the gradient and of its square, each corrected
    for starting at zero."""
    m = memory.setdefault("m", np.zeros_like(w))
    v = memory.setdefault("v", np.zeros_like(w))
    m += (1 - beta1) * (g - m)
    v += (1 - beta2) * (g * g - v)
    if correct:
        size = size / (1 - beta1**t)
        w -= size * m / (np.sqrt(v / (1 - beta2**t)) + eps)
    else:
        w -= size * m / (np.sqrt(v) + eps)


METHODS = {
    "AdaGrad": (adagrad, {}),
    "RMSProp": (rmsprop, {}),
    "AdaDelta": (adadelta, {}),
    "SGD, momentum 0.9": (sgd, {"momentum": 0.9}),
    "SGD, momentum 0.99": (sgd, {"momentum": 0.99}),
    "Adam": (adam, {}),
}


def step_all(rule, weights, gradients, memory, size, t, block=32_768, **settings):
    """One step for every array of weights, in blocks that fit the processor's cache."""
    for n, (w, g) in enumerate(zip(weights, gradients, strict=True)):
        w, g = w.reshape(-1), g.reshape(-1)
        for at in range(0, len(w), block):
            part = slice(at, at + block)
            rule(w[part], g[part], memory.setdefault((n, at), {}), size, t, **settings)


def chances(scores):
    """Scores to the chance of each kind, along the last axis."""
    out = np.exp(scores - scores.max(axis=-1, keepdims=True))
    out /= out.sum(axis=-1, keepdims=True)
    return out


def side_by_side(do, jobs):
    """Do every job, as many at once as the machine has cores. Numbers that run over are
    expected here: some step sizes are too large on purpose."""

    def quietly(job):
        with np.errstate(all="ignore"):
            return do(job)

    with threadpool_limits(1), ThreadPoolExecutor(os.cpu_count()) as pool:
        return list(pool.map(quietly, jobs))
```

## Read the digits and the film reviews

<sub>**kind** python</sub>

```python
# @name Read the digits and the film reviews
# @fetch digits_train https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz
# @fetch digits_train_labels https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz
# @fetch digits_test https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz
# @fetch digits_test_labels https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz
# @fetch reviews_train https://huggingface.co/datasets/stanfordnlp/imdb/resolve/e6281661ce1c48d982bc483cf8a173c1bbeb5d31/plain_text/train-00000-of-00001.parquet
# @fetch reviews_test https://huggingface.co/datasets/stanfordnlp/imdb/resolve/e6281661ce1c48d982bc483cf8a173c1bbeb5d31/plain_text/test-00000-of-00001.parquet
import gzip
import re
from collections import Counter

import pandas as pd
from scipy import sparse


def numbers(path, header):
    return np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8, offset=header)


def read_digits(images, labels):
    pictures = numbers(images, 16).reshape(-1, 784).astype(np.float32) / 255
    return pictures, numbers(labels, 8).astype(int)


def words_of(texts):
    return [set(re.findall(r"[a-z0-9']+", t.lower().replace("<br />", " "))) for t in texts]


def mark_words(reviews, place):
    """A row a review and a column a word: 1 where the review has the word."""
    rows = [sorted(place[w] for w in words if w in place) for words in reviews]
    starts = np.cumsum([0] + [len(r) for r in rows])
    columns = np.concatenate(rows).astype(np.int32)
    ones = np.ones(len(columns), np.float32)
    return sparse.csr_matrix((ones, columns, starts), shape=(len(rows), len(place)))


tables = [pd.read_parquet(path) for path in (reviews_train, reviews_test)]
words = [words_of(t["text"]) for t in tables]
# The 10,000 words that the most training reviews have, ties by the alphabet.
counts = Counter(w for review in words[0] for w in review)
counted = sorted(counts.items(), key=lambda c: (-c[1], c[0]))
place = {w: i for i, (w, _) in enumerate(counted[:10_000])}
digits = [
    read_digits(digits_train, digits_train_labels),
    read_digits(digits_test, digits_test_labels),
]
reviews = [
    (mark_words(w, place), t["label"].to_numpy()) for w, t in zip(words, tables, strict=True)
]
pd.DataFrame(
    [
        {
            "data": name,
            "to learn from": x.shape[0],
            "to test on": test[0].shape[0],
            "numbers in each": x.shape[1],
            "not zero, %": 100 * (x != 0).mean(),
        }
        for name, ((x, _), test) in (("digits (MNIST)", digits), ("film reviews (IMDB)", reviews))
    ]
).round(1)
```

**Output**

| data | to learn from | to test on | numbers in each | not zero, % |
| --- | --- | --- | --- | --- |
| digits (MNIST) | 60000 | 10000 | 784 | 19.1 |
| film reviews (IMDB) | 25000 | 25000 | 10000 | 1.3 |

## Digits and film reviews

Two problems with one best answer, so only the way there differs: tell ten digits apart, and tell
good film reviews from bad ones by which of 10,000 words they use, half of the words left out at
random each time. The second is what AdaGrad was made for, as most words are rare.

The paper says that each step was divided by the root of the count of steps so far. AdaGrad does
that by itself, so it would shrink its steps twice. Every method therefore runs both ways, with
ten step sizes from 0.0003 to 10, and SGD with two momentums. The tables take the best, by
training cost. The paper went over the reviews about 175
times, this does so 60 times.

## Logistic regression, every method at every step size

<sub>**kind** python</sub>

```python
# @name Logistic regression, every method at every step size
# @timeout 3600
SIZES = np.array([10 ** (n / 2) for n in range(-7, 3)])  # 0.0003, 0.001, 0.003, ... 10


def fit_linear(train, test, method, passes, drop=0.0, sizes=SIZES, l2=1e-4, seed=0):
    """Logistic regression once for each step size, side by side, on the same batches of 128:
    with steps that shrink, step t divided by the root of t as in the paper, and without."""
    (x, y), (x_new, y_new) = train, test
    rule, settings = METHODS[method]
    rng = np.random.default_rng(seed)
    kinds, runs = y.max() + 1, 2 * len(sizes)
    shrinks = np.repeat([True, False], len(sizes))
    w = np.zeros((x.shape[1], runs * kinds), np.float32)
    b = np.zeros((1, runs * kinds), np.float32)
    memory, t, costs = {"w": {}, "b": {}}, 0, []
    for _ in range(passes):
        order = rng.permutation(len(y))
        cost = np.zeros(runs)
        for at in range(0, len(y), 128):
            some = order[at : at + 128]
            seen, right = x[some], y[some]
            if drop:
                kept = rng.random(seen.nnz, np.float32) >= drop
                seen.data = seen.data * kept / np.float32(1 - drop)
            p = chances((seen @ w + b).reshape(len(some), runs, kinds))
            rows = np.arange(len(some))
            cost -= np.log(p[rows, :, right] + 1e-30).sum(axis=0)
            p[rows, :, right] -= 1
            off = p.reshape(len(some), -1) / np.float32(len(some))
            t += 1
            size = np.tile(sizes, 2) / np.where(shrinks, np.sqrt(t), 1)
            size = np.repeat(size, kinds).astype(np.float32)
            rule(w, seen.T @ off + np.float32(l2) * w, memory["w"], size, t, **settings)
            rule(b, off.sum(axis=0, keepdims=True), memory["b"], size, t, **settings)
        costs.append(cost / len(y))
    answers = (x_new @ w + b).reshape(len(y_new), runs, kinds).argmax(axis=2)
    wrong = 100 * (answers != y_new[:, None]).mean(axis=0)
    return pd.DataFrame(
        {
            "method": method,
            "shrinking steps": np.repeat(shrinks, passes),
            "size": np.repeat(np.tile(sizes, 2), passes),
            "pass": np.tile(np.arange(1, passes + 1), runs),
            "cost": np.array(costs).T.ravel(),
            "wrong on new, %": np.repeat(wrong, passes),
        }
    )


TASKS = {"digits": (*digits, 45, 0.0), "reviews": (*reviews, 60, 0.5)}
LINEAR = [m for m in METHODS if m != "AdaDelta"]
jobs = [(task, method) for task in TASKS for method in LINEAR]


def do(job):
    out = fit_linear(*TASKS[job[0]][:2], job[1], *TASKS[job[0]][2:])
    out.insert(0, "task", job[0])
    return out


linear = pd.concat(side_by_side(do, jobs), ignore_index=True)
linear
```

**Output**

| task | method | shrinking steps | size | pass | cost | wrong on new, % |
| --- | --- | --- | --- | --- | --- | --- |
| digits | AdaGrad | True | 0.0003162 | 1 | 2.229 | 33.15 |
| digits | AdaGrad | True | 0.0003162 | 2 | 2.211 | 33.15 |
| digits | AdaGrad | True | 0.0003162 | 3 | 2.205 | 33.15 |
| digits | AdaGrad | True | 0.0003162 | 4 | 2.201 | 33.15 |
| digits | AdaGrad | True | 0.0003162 | 5 | 2.198 | 33.15 |
| digits | AdaGrad | True | 0.0003162 | 6 | 2.195 | 33.15 |
| digits | AdaGrad | True | 0.0003162 | 7 | 2.193 | 33.15 |
| digits | AdaGrad | True | 0.0003162 | 8 | 2.191 | 33.15 |
| digits | AdaGrad | True | 0.0003162 | 9 | 2.19 | 33.15 |
| digits | AdaGrad | True | 0.0003162 | 10 | 2.189 | 33.15 |
| digits | AdaGrad | True | 0.0003162 | 11 | 2.187 | 33.15 |
| digits | AdaGrad | True | 0.0003162 | 12 | 2.186 | 33.15 |
| digits | AdaGrad | True | 0.0003162 | 13 | 2.185 | 33.15 |
| digits | AdaGrad | True | 0.0003162 | 14 | 2.184 | 33.15 |
| digits | AdaGrad | True | 0.0003162 | 15 | 2.183 | 33.15 |
| digits | AdaGrad | True | 0.0003162 | 16 | 2.183 | 33.15 |
| digits | AdaGrad | True | 0.0003162 | 17 | 2.182 | 33.15 |
| digits | AdaGrad | True | 0.0003162 | 18 | 2.181 | 33.15 |
| digits | AdaGrad | True | 0.0003162 | 19 | 2.18 | 33.15 |
| digits | AdaGrad | True | 0.0003162 | 20 | 2.18 | 33.15 |

*…showing 20 of 10500 rows*

## Each method at its best step size

<sub>**kind** python</sub>

```python
# @name Each method at its best step size
PAPER_FIGURE_1 = {  # its figure 1 at the end, read off the drawing
    ("digits", "AdaGrad"): 0.46,
    ("digits", "SGD"): 0.265,
    ("digits", "Adam"): 0.255,
    ("reviews", "AdaGrad"): 0.245,
    ("reviews", "RMSProp"): 0.26,
    ("reviews", "SGD"): 0.35,
    ("reviews", "Adam"): 0.24,
}


def family(method):
    """SGD counts once: its momentum is searched too, as the paper did."""
    return method.split(",")[0]


ends = linear[linear["pass"] == linear.groupby("task")["pass"].transform("max")].copy()
ends["who"] = ends["method"].map(family)
lowest = ends.loc[ends.groupby(["task", "shrinking steps", "who"])["cost"].idxmin()]
linear_table = lowest[
    ["task", "shrinking steps", "who", "method", "size", "cost", "wrong on new, %"]
].reset_index(drop=True)
linear_table["the paper, cost"] = [
    PAPER_FIGURE_1.get(key) for key in zip(linear_table["task"], linear_table["who"], strict=True)
]
linear_table.round(4)
```

**Output**

| task | shrinking steps | who | method | size | cost | wrong on new, % | the paper, cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| digits | False | AdaGrad | AdaGrad | 0.1 | 0.2456 | 7.47 | 0.46 |
| digits | False | Adam | Adam | 0.001 | 0.2482 | 7.5 | 0.255 |
| digits | False | RMSProp | RMSProp | 0.001 | 0.2561 | 7.54 |  |
| digits | False | SGD | SGD, momentum 0.99 | 0.0032 | 0.2494 | 7.41 | 0.265 |
| digits | True | AdaGrad | AdaGrad | 0.3162 | 0.2965 | 8.48 | 0.46 |
| digits | True | Adam | Adam | 0.1 | 0.2454 | 7.39 | 0.255 |
| digits | True | RMSProp | RMSProp | 0.1 | 0.2535 | 7.6 |  |
| digits | True | SGD | SGD, momentum 0.99 | 0.3162 | 0.2454 | 7.59 | 0.265 |
| reviews | False | AdaGrad | AdaGrad | 0.0316 | 0.2517 | 11.36 | 0.245 |
| reviews | False | Adam | Adam | 0.0003 | 0.2575 | 11.21 | 0.24 |
| reviews | False | RMSProp | RMSProp | 0.0003 | 0.2737 | 10.84 | 0.26 |
| reviews | False | SGD | SGD, momentum 0.99 | 0.0032 | 0.2686 | 11.74 | 0.35 |
| reviews | True | AdaGrad | AdaGrad | 0.1 | 0.3422 | 12.5 | 0.245 |
| reviews | True | Adam | Adam | 0.0316 | 0.2513 | 11.44 | 0.24 |
| reviews | True | RMSProp | RMSProp | 0.0316 | 0.2734 | 11.07 | 0.26 |
| reviews | True | SGD | SGD, momentum 0.99 | 0.1 | 0.261 | 11.43 | 0.35 |

## Digits and film reviews, pass by pass

<sub>**kind** python</sub>

```python
# @name Digits and film reviews, pass by pass
import matplotlib.pyplot as plt

plt.style.use("strata")
COLORS = {"Adam": "C0", "SGD": "C1", "AdaGrad": "C2", "RMSProp": "C3", "AdaDelta": "C4"}


def draw_linear(linear, table):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), sharex="col", sharey="col")
    keys = ["task", "method", "size", "shrinking steps"]
    for row, shrink in enumerate((True, False)):
        for ax, task in zip(axes[row], ("digits", "reviews"), strict=True):
            some = table[(table["task"] == task) & (table["shrinking steps"] == shrink)]
            for best in some.to_dict("records"):
                run = linear[(linear[keys] == [best[k] for k in keys]).all(axis=1)]
                ax.plot(run["pass"], run["cost"], color=COLORS[best["who"]], label=best["who"])
            how = "steps shrink as 1/√t" if shrink else "steps do not shrink"
            ax.set_title(f"{task.capitalize()}, {how}")
            ax.legend()
    axes[0, 0].set_ylim(0.23, 0.6)
    axes[0, 1].set_ylim(0.23, 0.6)
    for ax in axes[1]:
        ax.set_xlabel("passes over the data")
    for ax in axes[:, 0]:
        ax.set_ylabel("training cost")
    fig.tight_layout()
    return fig


draw_linear(linear, linear_table)
```

![cell output](results/1.png)

## How forgiving is it?

A method is easy to use if many step sizes work. Here a size works when its cost ends within 10%
of the lowest that any method reached on that problem.

## How exact must the step size be?

<sub>**kind** python</sub>

```python
# @name How exact must the step size be?
# Of the ten sizes, each about three times the last: how many end within 10% of the lowest
# cost that any method reached?
goals = ends.groupby("task")["cost"].min()
near = ends.assign(near=ends["cost"] <= 1.1 * ends["task"].map(goals))
tuning = (
    near.groupby(["task", "method", "shrinking steps"])["near"]
    .sum()
    .unstack(["task", "shrinking steps"])
    .rename(columns={True: "steps shrink", False: "steps do not"})
)
tuning.columns = [f"{task}, {how}" for task, how in tuning.columns]
tuning["of 40"] = tuning.sum(axis=1)
tuning = tuning.sort_values("of 40", ascending=False)
tuning.reset_index()
```

**Output**

| method | digits, steps do not | digits, steps shrink | reviews, steps do not | reviews, steps shrink | of 40 |
| --- | --- | --- | --- | --- | --- |
| Adam | 3 | 3 | 2 | 3 | 11 |
| SGD, momentum 0.99 | 3 | 3 | 2 | 2 | 10 |
| SGD, momentum 0.9 | 3 | 3 | 2 | 2 | 10 |
| RMSProp | 3 | 3 | 1 | 1 | 8 |
| AdaGrad | 4 | 0 | 3 | 0 | 7 |

## A network with dropout

Two layers of 1,000, with half of the numbers inside left out at random. The paper trained for 200
passes over the digits, and this trains for 15. Each method tries four step sizes for three
passes, and its best two go on to the end. Its AdaDelta, the slowest in the figure, may have had
less tuning: here it gets its step size searched like the others.

## A network with dropout

<sub>**kind** python</sub>

```python
# @name A network with dropout
# @timeout 3600
def start_network(rng, widths=(784, 1000, 1000, 10)):
    """Weights and offsets of each layer. The last layer starts small."""
    layers = []
    for n, (a, b) in enumerate(zip(widths[:-1], widths[1:], strict=True)):
        spread = np.sqrt(2 / a) * (0.1 if n == len(widths) - 2 else 1)
        layers += [spread * rng.standard_normal((a, b), np.float32), np.zeros(b, np.float32)]
    return [w.astype(np.float32) for w in layers]


def answer(layers, x):
    for w, b in zip(layers[:-2:2], layers[1:-2:2], strict=True):
        x = np.maximum(x @ w + b, 0)
    return (x @ layers[-2] + layers[-1]).argmax(axis=1)


def cost_and_slopes(layers, x, y, rng, drop=0.5):
    """The cost of some pictures, summed, and the gradient of its mean for every array. Half
    of the numbers inside the network are left out at random."""
    seen = [x]
    for w, b in zip(layers[:-2:2], layers[1:-2:2], strict=True):
        x = np.maximum(x @ w + b, 0)
        x *= rng.random(x.shape, np.float32) >= drop
        x /= np.float32(1 - drop)
        seen.append(x)
    p, rows = chances(x @ layers[-2] + layers[-1]), np.arange(len(y))
    cost = -np.log(p[rows, y] + 1e-30).sum()
    p[rows, y] -= 1
    off, slopes = p / np.float32(len(y)), []
    for n in range(len(seen) - 1, -1, -1):
        slopes = [seen[n].T @ off, off.sum(axis=0)] + slopes
        if n:
            off = (off @ layers[2 * n].T) * (seen[n] > 0) / np.float32(1 - drop)
    return cost, slopes


def train_network(method, size, passes, state=None, seed=0):
    """Train, or train on from `state`. Returns a row for each pass, and the state."""
    (x, y), (x_new, y_new) = digits
    rule, settings = METHODS[method]
    if state is None:
        rng = np.random.default_rng(seed)
        state = {"rng": rng, "layers": start_network(rng), "memory": {}, "t": 0, "log": []}
    layers, rng = state["layers"], state["rng"]
    for _ in range(passes):
        order, total = rng.permutation(len(y)), 0.0
        for at in range(0, len(y), 128):
            some = order[at : at + 128]
            cost, slopes = cost_and_slopes(layers, x[some], y[some], rng)
            total += cost
            state["t"] += 1
            step_all(rule, layers, slopes, state["memory"], size, state["t"], **settings)
        wrong = 100 * (answer(layers, x_new) != y_new).mean()
        state["log"].append(
            {
                "method": method,
                "size": size,
                "pass": len(state["log"]) + 1,
                "cost": total / len(y),
                "wrong on new, %": wrong,
            }
        )
        if not total / len(y) < 5:
            break  # it has blown up, or is about to
    return state


# Four sizes each, for a few passes. The best two then go on to the end.
TRIES = {
    "AdaGrad": (0.003, 0.01, 0.03, 0.1),
    "RMSProp": (0.0001, 0.0003, 0.001, 0.003),
    "AdaDelta": (0.3, 1, 3, 10),
    "SGD, momentum 0.9": (0.01, 0.03, 0.1, 0.3),
    "Adam": (0.0001, 0.0003, 0.001, 0.003),
}
SHORT, LONG = 3, 15
jobs = [(method, size) for method, sizes in TRIES.items() for size in sizes]


def last_cost(state):
    return state["log"][-1]["cost"] if len(state["log"]) >= SHORT else np.inf


tried = dict(zip(jobs, side_by_side(lambda job: train_network(*job, SHORT), jobs), strict=True))
best_two = []
for method in TRIES:
    own = [job for job in jobs if job[0] == method]
    best_two += sorted(own, key=lambda job: last_cost(tried[job]))[:2]
side_by_side(lambda job: train_network(*job, LONG - SHORT, tried[job]), best_two)
network = pd.DataFrame([row for job in jobs for row in tried[job]["log"]])
network
```

**Output**

| method | size | pass | cost | wrong on new, % |
| --- | --- | --- | --- | --- |
| AdaGrad | 0.003 | 1 | 0.3538 | 5.54 |
| AdaGrad | 0.003 | 2 | 0.209 | 4.54 |
| AdaGrad | 0.003 | 3 | 0.172 | 3.98 |
| AdaGrad | 0.01 | 1 | 0.2821 | 3.53 |
| AdaGrad | 0.01 | 2 | 0.1311 | 2.71 |
| AdaGrad | 0.01 | 3 | 0.1002 | 2.46 |
| AdaGrad | 0.01 | 4 | 0.08435 | 2.09 |
| AdaGrad | 0.01 | 5 | 0.07123 | 1.95 |
| AdaGrad | 0.01 | 6 | 0.06304 | 1.89 |
| AdaGrad | 0.01 | 7 | 0.05557 | 1.77 |
| AdaGrad | 0.01 | 8 | 0.0495 | 1.81 |
| AdaGrad | 0.01 | 9 | 0.0455 | 1.66 |
| AdaGrad | 0.01 | 10 | 0.04278 | 1.67 |
| AdaGrad | 0.01 | 11 | 0.03723 | 1.67 |
| AdaGrad | 0.01 | 12 | 0.03513 | 1.67 |
| AdaGrad | 0.01 | 13 | 0.03285 | 1.55 |
| AdaGrad | 0.01 | 14 | 0.02946 | 1.54 |
| AdaGrad | 0.01 | 15 | 0.02839 | 1.62 |
| AdaGrad | 0.03 | 1 | 0.539 | 4.5 |
| AdaGrad | 0.03 | 2 | 0.186 | 3.24 |

*…showing 20 of 180 rows*

## The network at the end

<sub>**kind** python</sub>

```python
# @name The network at the end
# Its figure 2a, read off the drawing: training cost after 15 passes, and after all 200.
PAPER_FIGURE_2 = {
    "Adam": (0.052, 0.0065),
    "SGD": (0.067, 0.0104),
    "AdaDelta": (0.085, 0.0129),
    "RMSProp": (0.051, 0.0150),
    "AdaGrad": (0.061, 0.0168),
}
deep_runs = network.assign(who=network["method"].map(family))
finished = deep_runs[deep_runs["pass"] == LONG]
network_table = finished.loc[finished.groupby("who")["cost"].idxmin()].sort_values("cost")
network_table = network_table.set_index("who")[["size", "cost", "wrong on new, %"]]
for place, at in enumerate((15, 200)):
    network_table[f"the paper, after {at}"] = {k: v[place] for k, v in PAPER_FIGURE_2.items()}
network_table.reset_index().round(4)
```

**Output**

| who | size | cost | wrong on new, % | the paper, after 15 | the paper, after 200 |
| --- | --- | --- | --- | --- | --- |
| AdaGrad | 0.01 | 0.0284 | 1.62 | 0.061 | 0.0168 |
| Adam | 0.0003 | 0.0289 | 1.62 | 0.052 | 0.0065 |
| AdaDelta | 1 | 0.0385 | 1.63 | 0.085 | 0.0129 |
| RMSProp | 0.0003 | 0.0407 | 1.75 | 0.051 | 0.015 |
| SGD | 0.03 | 0.041 | 1.71 | 0.067 | 0.0104 |

## The network, pass by pass

<sub>**kind** python</sub>

```python
# @name The network, pass by pass
import matplotlib.pyplot as plt

plt.style.use("strata")


def draw_network(runs, table):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    for who, best in table.iterrows():
        run = runs[(runs["who"] == who) & (runs["size"] == best["size"])]
        left.semilogy(run["pass"], run["cost"], color=COLORS[who], label=who)
        right.plot(run["pass"], run["wrong on new, %"], color=COLORS[who], label=who)
    left.set_title("Training cost")
    right.set_title("New digits wrong, %")
    right.set_ylim(1, 4)
    for ax in (left, right):
        ax.set_xlabel("passes over the digits")
        ax.legend()
    fig.tight_layout()
    return fig


draw_network(deep_runs, network_table)
```

![cell output](results/2.png)

## Multiply the gradients

Adam divides by the size of past gradients, so their scale should not matter, not even if each
weight has a scale of its own. The small number epsilon in that division, 0.00000001, sets a
limit. Where is it?

## Multiply the gradients

<sub>**kind** python</sub>

```python
# @name Multiply the gradients
def cost_when_scaled(factors, method="Adam", size=0.001, passes=5, seed=0, **settings):
    """Logistic regression on digits, with every gradient multiplied by a number: one for all,
    or one for each weight. Returns the cost of the last pass."""
    x, y = digits[0]
    rule, usual = METHODS[method]
    rng, w, memory, t = np.random.default_rng(seed), np.zeros((784, 10)), {}, 0
    for _ in range(passes):
        order, cost = rng.permutation(len(y)), 0.0
        for at in range(0, len(y), 128):
            some = order[at : at + 128]
            p, rows = chances((x[some] @ w).astype(float)), np.arange(len(some))
            cost -= np.log(p[rows, y[some]] + 1e-300).sum()
            p[rows, y[some]] -= 1
            t += 1
            rule(w, factors * (x[some].T @ p) / len(some), memory, size, t, **usual, **settings)
    return cost / len(y)


# A number of its own for every weight, from 0.01 to 100.
own_factors = 10 ** np.random.default_rng(1).uniform(-2, 2, size=(784, 10))
FACTORS = [1, 1e-2, 1e-4, 1e-6, 1e-8, 1e-10]
rows = [("Adam", "each weight its own, 0.01 to 100", own_factors, {"size": 0.001})]
rows += [("Adam", f"all by {f:g}", f, {"size": 0.001}) for f in FACTORS]
rows += [("SGD, momentum 0.9", "each weight its own, 0.01 to 100", own_factors, {"size": 0.1})]
rows += [("SGD, momentum 0.9", f"all by {f:g}", f, {"size": 0.1}) for f in (1, 1e-2, 1e-4)]
found = side_by_side(lambda r: cost_when_scaled(r[2], r[0], **r[3]), rows)
scaled = pd.DataFrame(
    [
        {"method": m, "gradients multiplied": what, "cost": c}
        for (m, what, *_), c in zip(rows, found, strict=True)
    ]
)
usual_cost = scaled[scaled["gradients multiplied"] == "all by 1"].set_index("method")["cost"]
scaled["against no change"] = scaled["cost"] / scaled["method"].map(usual_cost)
scaled.round(4)
```

**Output**

| method | gradients multiplied | cost | against no change |
| --- | --- | --- | --- |
| Adam | each weight its own, 0.01 to 100 | 0.2909 | 1 |
| Adam | all by 1 | 0.2909 | 1 |
| Adam | all by 0.01 | 0.2909 | 1 |
| Adam | all by 0.0001 | 0.2925 | 1.006 |
| Adam | all by 1e-06 | 0.3416 | 1.174 |
| Adam | all by 1e-08 | 1.181 | 4.062 |
| Adam | all by 1e-10 | 2.28 | 7.838 |
| SGD, momentum 0.9 | each weight its own, 0.01 to 100 | 0.5775 | 2.045 |
| SGD, momentum 0.9 | all by 1 | 0.2824 | 1 |
| SGD, momentum 0.9 | all by 0.01 | 0.4857 | 1.72 |
| SGD, momentum 0.9 | all by 0.0001 | 2.095 | 7.418 |

## Is the correction needed?

Adam's two running means start at zero, so at first they are too small, and Adam divides that out.
The paper switched this off while training a variational autoencoder, a network that learns to
draw digits. This does the same on 10,000 digits for ten passes. A step size with no point blew
up, or ended above 260.

## Adam without its correction, on an autoencoder

<sub>**kind** python</sub>

```python
# @name Adam without its correction, on an autoencoder
# @timeout 3600
def soft(z):
    return np.maximum(z, 0) + np.log1p(np.exp(-np.abs(z)))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def start_autoencoder(rng, seen=784, hidden=500, inner=50):
    layers = []
    for a, b in ((seen, hidden), (hidden, 2 * inner), (inner, hidden), (hidden, seen)):
        layers += [rng.standard_normal((a, b), np.float32) / np.sqrt(a), np.zeros(b, np.float32)]
    layers[2] *= 0.1
    return [w.astype(np.float32) for w in layers]


def bound_and_slopes(layers, x, rng):
    """The paper's variational autoencoder: the cost, summed, and the gradient of its mean."""
    w1, b1, w2, b2, w3, b3, w4, b4 = layers
    into = x @ w1 + b1
    h = soft(into)
    mean, log_var = np.split(h @ w2 + b2, 2, axis=1)
    noise = rng.standard_normal(mean.shape, np.float32) * np.exp(log_var / 2)
    z = mean + noise
    out = z @ w3 + b3
    k = soft(out)
    y = k @ w4 + b4
    cost = (soft(y) - x * y).sum() + 0.5 * (mean**2 + np.exp(log_var) - 1 - log_var).sum()
    n = np.float32(len(x))
    dy = (sigmoid(y) - x) / n
    dk = (dy @ w4.T) * sigmoid(out)
    dz = dk @ w3.T
    dq = np.hstack([dz + mean / n, dz * noise / 2 + (np.exp(log_var) - 1) / (2 * n)])
    dh = (dq @ w2.T) * sigmoid(into)
    slopes = []
    for seen, off in ((x, dh), (h, dq), (z, dk), (k, dy)):
        slopes += [seen.T @ off, off.sum(axis=0)]
    return cost, slopes


def train_autoencoder(size, beta1, beta2, correct, pictures=10_000, passes=10, seed=0):
    """The cost of a picture over the last pass, or infinity if training blew up."""
    x, rng = digits[0][0][:pictures], np.random.default_rng(seed)
    layers, memory, t = start_autoencoder(rng), {}, 0
    for _ in range(passes):
        order, total = rng.permutation(len(x)), 0.0
        for at in range(0, len(x), 100):
            cost, slopes = bound_and_slopes(layers, x[order[at : at + 100]], rng)
            total += cost
            t += 1
            step_all(
                adam, layers, slopes, memory, size, t, beta1=beta1, beta2=beta2, correct=correct
            )
        if not total / len(x) < 1e4:
            return np.inf
    return total / len(x)


STEPS = [10 ** (n / 2) for n in range(-8, -3)]  # 0.0001, 0.0003, 0.001, 0.003, 0.01
jobs = [
    {"beta1": beta1, "beta2": beta2, "size": size, "correct": correct}
    for beta1 in (0.0, 0.9)
    for beta2 in (0.99, 0.999, 0.9999)
    for size in STEPS
    for correct in (True, False)
]
costs = side_by_side(lambda job: train_autoencoder(**job), jobs)
correction = pd.DataFrame(jobs).assign(cost=costs)
correction["correct"] = correction["correct"].map({True: "corrected", False: "not corrected"})
shown = correction.pivot(index=["beta1", "beta2", "correct"], columns="size", values="cost")
shown.round(1).rename(columns=lambda size: f"step {size:.1g}").reset_index()
```

**Output**

| beta1 | beta2 | correct | step 0.0001 | step 0.0003 | step 0.001 | step 0.003 | step 0.01 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.99 | corrected | 160.3 | 145.7 | 135 | 129.6 | 148.3 |
| 0 | 0.99 | not corrected | 157.9 | 146.3 | 138.8 | 142.9 | inf |
| 0 | 0.999 | corrected | 163.6 | 146.3 | 135.1 | 130.6 | 143.2 |
| 0 | 0.999 | not corrected | 152.9 | 146.6 | 151 | inf | inf |
| 0 | 0.9999 | corrected | 164.1 | 146.4 | 135.2 | 130.8 | 145.6 |
| 0 | 0.9999 | not corrected | 148.2 | 152.6 | inf | inf | inf |
| 0.9 | 0.99 | corrected | 158.4 | 139.8 | 122.4 | 114.2 | 119.6 |
| 0.9 | 0.99 | not corrected | 157.5 | 139.8 | 123.8 | 114.9 | 129.5 |
| 0.9 | 0.999 | corrected | 161.5 | 140.1 | 122.7 | 114.8 | 124 |
| 0.9 | 0.999 | not corrected | 150.5 | 133 | 121.1 | 159.1 | 213.9 |
| 0.9 | 0.9999 | corrected | 162.1 | 140.2 | 122.8 | 114.9 | 124.1 |
| 0.9 | 0.9999 | not corrected | 135 | 122.6 | 167.5 | 213.8 | inf |

## With and without the correction

<sub>**kind** python</sub>

```python
# @name With and without the correction
import matplotlib.pyplot as plt

plt.style.use("strata")


def draw_correction(correction):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True, sharey=True)
    for (beta1, beta2), ax in zip(
        [(a, b) for a in (0.0, 0.9) for b in (0.99, 0.999, 0.9999)], axes.flat, strict=True
    ):
        some = correction[(correction["beta1"] == beta1) & (correction["beta2"] == beta2)]
        for (name, run), look in zip(some.groupby("correct"), ("o-", "s--"), strict=True):
            run = run[np.isfinite(run["cost"])]
            ax.semilogx(run["size"], run["cost"], look, label=name)
        ax.set_title(f"beta1 {beta1:g}, beta2 {beta2:g}")
        ax.set_ylim(100, 260)
    for ax in axes[1]:
        ax.set_xlabel("step size")
    for ax in axes[:, 0]:
        ax.set_ylabel("cost of a digit")
    axes[0, 0].legend()
    fig.tight_layout()
    return fig


draw_correction(correction)
```

![cell output](results/3.png)

## Does it always get there?

The paper has a proof that Adam gets as good as the best fixed answer on any convex problem.
[Reddi, Kale and Kumar (2018)](https://arxiv.org/abs/1904.09237) found the proof wrong, and gave a
problem with one number to choose. One time in 101 it gets a large push to the left, the other
times a small one to the right. The large ones win on average. Adam divides them by their own
size and forgets them soon after.

## A convex problem that Adam gets wrong

<sub>**kind** python</sub>

```python
# @name A convex problem that Adam gets wrong
def play(rule, steps, size, seen=(), **settings):
    """Reddi, Kale and Kumar's problem. The cost of a number x from -1 to 1 is 1010 x one time
    in 101, and -10 x the other times. Added up it falls to the left, so -1 is best. Returns
    x, and how much more than at -1 was paid per step so far, at the counts in `seen`."""
    x, memory, regret, out = 0.0, [0.0, 0.0, 0.0], 0.0, []
    for t in range(1, steps + 1):
        slope = 1010.0 if t % 101 == 1 else -10.0
        regret += slope * (x + 1)
        x = min(1.0, max(-1.0, x - rule(slope, memory, size / t**0.5, t, **settings)))
        if t in seen:
            out.append((t, x, regret / t))
    return out


def adam_number(g, memory, size, t, beta1=0.9, beta2=0.999, never_forget=False):
    """Adam's step for one number. `never_forget` is Reddi and others' AMSGrad: divide by the
    largest mean of squares so far."""
    memory[0] += (1 - beta1) * (g - memory[0])
    memory[1] += (1 - beta2) * (g * g - memory[1])
    if never_forget:
        memory[2] = max(memory[2], memory[1])
        return size * memory[0] / (memory[2] ** 0.5 + 1e-8)
    corrected = memory[1] / (1 - beta2**t)
    return size * memory[0] / (1 - beta1**t) / (corrected**0.5 + 1e-8)


def adagrad_number(g, memory, size, t):
    memory[0] += g * g
    return size * t**0.5 * g / (memory[0] ** 0.5 + 1e-8)  # it shrinks its steps by itself


COUNTS = tuple(int(10 ** (n / 4)) for n in range(8, 25))  # up to 1,000,000
PLAYERS = {
    "Adam, beta2 0.99": (adam_number, {"beta2": 0.99}),
    "Adam, as usual": (adam_number, {}),
    "AMSGrad": (adam_number, {"never_forget": True}),
    "AdaGrad": (adagrad_number, {}),
}
convex = pd.DataFrame(
    [
        {"method": name, "step size": size, "steps": t, "x": x, "paid too much per step": r}
        for name, (rule, settings) in PLAYERS.items()
        for size in (0.1, 1.0)
        for t, x, r in play(rule, COUNTS[-1], size, COUNTS, **settings)
    ]
)
convex[convex["steps"] == COUNTS[-1]].round(3).reset_index(drop=True)
```

**Output**

| method | step size | steps | x | paid too much per step |
| --- | --- | --- | --- | --- |
| Adam, beta2 0.99 | 0.1 | 1000000 | 1 | 0.199 |
| Adam, beta2 0.99 | 1 | 1000000 | 1 | 0.258 |
| Adam, as usual | 0.1 | 1000000 | -0.012 | 0.099 |
| Adam, as usual | 1 | 1000000 | 1 | 0.254 |
| AMSGrad | 0.1 | 1000000 | -0.99 | 0.016 |
| AMSGrad | 1 | 1000000 | -0.993 | 0.102 |
| AdaGrad | 0.1 | 1000000 | -0.195 | 0.096 |
| AdaGrad | 1 | 1000000 | -0.99 | 0.109 |

## Where they end up

<sub>**kind** python</sub>

```python
# @name Where they end up
import matplotlib.pyplot as plt

plt.style.use("strata")


def draw_convex(convex, size=1.0):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    some = convex[convex["step size"] == size]
    for (name, run), color in zip(
        some.groupby("method", sort=False), ("C3", "C0", "C1", "C2"), strict=True
    ):
        left.semilogx(run["steps"], run["x"], color=color, label=name)
        right.loglog(run["steps"], run["paid too much per step"], color=color, label=name)
    left.set_title("Where x is. Best is -1, worst is 1")
    right.axhline(20 / 101, color="gray", lw=1, ls=":")
    right.set_title("Paid too much, per step. Dotted: always at 1")
    for ax in (left, right):
        ax.set_xlabel("steps")
    right.legend()  # for both
    fig.tight_layout()
    return fig


draw_convex(convex)
```

![cell output](results/4.png)

## Next to the paper

Costs are training costs over the last pass, each method at its best step size. The paper's are
read off its figures, since it prints none.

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


def at_most(share, cost, than):
    """Is a cost at most this share above another? A missing one must not pass for a failure."""
    if np.isnan(cost) or np.isnan(than):
        raise ValueError("a result is missing")
    return cost <= (1 + share) * than


def costs_as(costs, *names):
    return ", ".join(f"{name} {costs[name]:.3f}" for name in names)


fits = linear_table.set_index(["task", "shrinking steps", "who"])["cost"]
shrunk, constant = fits["digits"][True], fits["digits"][False]
best_fits = linear_table.groupby(["task", "who"])["cost"].min()
reviews_best = best_fits["reviews"]
deep = network_table["cost"]

# Adam with the settings its paper gives, against its best step size on each problem.
adam_ends = ends[(ends["method"] == "Adam") & ~ends["shrinking steps"]].set_index("size")
adam_deep = network[(network["method"] == "Adam") & (network["pass"] == LONG)]
adam_deep = adam_deep.set_index("size")["cost"]


def usual(costs):
    return costs[np.isclose(costs.index, 0.001)].item()


as_given = {
    "digits": usual(adam_ends[adam_ends["task"] == "digits"]["cost"]) / best_fits["digits", "Adam"],
    "reviews": usual(adam_ends[adam_ends["task"] == "reviews"]["cost"]) / reviews_best["Adam"],
    "network": usual(adam_deep) / deep["Adam"],
}
moved = scaled.set_index(["method", "gradients multiplied"])["against no change"]
OWN = "each weight its own, 0.01 to 100"
trained = correction[(correction["beta1"] == 0.9) & (correction["beta2"] == 0.9999)]
trained = trained.pivot(index="size", columns="correct", values="cost")
usable = trained <= 1.1 * trained["corrected"].min()

claims = pd.DataFrame(
    [
        (
            "Logistic regression on digits: Adam does as well as SGD with momentum",
            costs_as(shrunk, "Adam", "SGD"),
            word([at_most(0.05, shrunk["Adam"], shrunk["SGD"])]),
        ),
        (
            "There, both do better than AdaGrad, with steps that shrink as 1/√t",
            costs_as(shrunk, "AdaGrad"),
            word(not at_most(0.05, shrunk["AdaGrad"], shrunk[who]) for who in ("Adam", "SGD")),
        ),
        (
            "Film reviews: Adam does as well as AdaGrad",
            costs_as(reviews_best, "Adam", "AdaGrad"),
            word([at_most(0.05, reviews_best["Adam"], reviews_best["AdaGrad"])]),
        ),
        (
            "There, both beat SGD by a large margin (its figure: by about 45%)",
            f"{costs_as(reviews_best, 'SGD')}: "
            f"{100 * (reviews_best['SGD'] / reviews_best['Adam'] - 1):.0f}% above Adam",
            word(
                not at_most(0.10, reviews_best["SGD"], reviews_best[who])
                for who in ("Adam", "AdaGrad")
            ),
        ),
        (
            "A network with dropout: Adam ends well below the other four methods",
            costs_as(deep, *deep.index),
            word(not at_most(0.05, cost, deep["Adam"]) for cost in deep.drop("Adam")),
        ),
        (
            "The settings it gives, 0.001 first of all, are good ones",
            "their cost against Adam's best step size: "
            + ", ".join(f"{100 * (share - 1):+.0f}% on {on}" for on, share in as_given.items()),
            word(at_most(0.25, share, 1.0) for share in as_given.values()),
        ),
        (
            "Rescaling each weight's gradient changes nothing",
            f"cost {100 * (moved['Adam', OWN] - 1):+.2f}% with factors of 0.01 to 100; "
            f"SGD's {100 * (moved['SGD, momentum 0.9', OWN] - 1):+.0f}%",
            word([abs(moved["Adam", OWN] - 1) <= 0.01]),
        ),
        (
            "Its correction matters when beta2 is close to 1",
            f"at 0.9999, {usable['corrected'].sum()} of {len(usable)} step sizes end within 10% "
            f"of the best with it, {usable['not corrected'].sum()} without; best cost "
            f"{trained['corrected'].min():.1f} and {trained['not corrected'].min():.1f}",
            word(
                [
                    usable["not corrected"].sum() < usable["corrected"].sum()
                    or trained["not corrected"].min() > 1.01 * trained["corrected"].min()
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
| Logistic regression on digits: Adam does as well as SGD with momentum | Adam 0.245, SGD 0.245 | holds |
| There, both do better than AdaGrad, with steps that shrink as 1/√t | AdaGrad 0.297 | holds |
| Film reviews: Adam does as well as AdaGrad | Adam 0.251, AdaGrad 0.252 | holds |
| There, both beat SGD by a large margin (its figure: by about 45%) | SGD 0.261: 4% above Adam | does not hold |
| A network with dropout: Adam ends well below the other four methods | AdaGrad 0.028, Adam 0.029, AdaDelta 0.038, RMSProp 0.041, SGD 0.041 | in part |
| The settings it gives, 0.001 first of all, are good ones | their cost against Adam's best step size: +1% on digits, +3% on reviews, +60% on network | in part |
| Rescaling each weight's gradient changes nothing | cost +0.00% with factors of 0.01 to 100; SGD's +105% | holds |
| Its correction matters when beta2 is close to 1 | at 0.9999, 3 of 5 step sizes end within 10% of the best with it, 1 without; best cost 114.9 and 122.6 | holds |

## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. Five things were
settled later:

- A smaller step size, 0.0003, joined the grid, as Adam's best was at its edge.
- Adam's share of good step sizes must be the largest by more than one of forty. At first being
  the largest was enough, and Adam leads by one.
- On the network, each of the other four methods is a mark of its own, passed when its cost is more
  than 5% above Adam's. At first Adam had to be the lowest of all. AdaGrad is lower by 2%, which
  is a tie, so the claim would not have held.
- Reddi's problem passes if what is paid too much per step at least halves over the last tenfold
  of steps. Before, the rule only said that it goes to zero.
- On film reviews, errors on new reviews are held to the same marks as the costs.

A cell that says *not tested* is one that this notebook cannot answer: a proof is not a
measurement, convolutional networks take hours on four cores, and SFO is other people's code.

## The main claims, tested

<sub>**kind** python</sub>

```python
# @name The main claims, tested
NOTHING = ("", "not tested")
own = claims["verdict"]
best_rows = linear_table.loc[linear_table.groupby(["task", "who"])["cost"].idxmin()]
wrong_reviews = best_rows[best_rows["task"] == "reviews"].set_index("who")["wrong on new, %"]
wrong_digits = network_table["wrong on new, %"]
good = tuning["of 40"]
next_good = good.drop("Adam").max()

# Reddi's problem: what was paid too much per step should go to zero as the steps go on.
paid = convex.pivot(index=["method", "step size"], columns="steps", values="paid too much per step")
fell = paid[COUNTS[-1]] / paid[COUNTS[-5]]  # over the last tenfold of steps
adam_fell = fell[[name.startswith("Adam") for name, _ in fell.index]]
adam_paid = paid.loc[adam_fell.index, COUNTS[-1]]

MAIN = [
    (
        "Adam matches SGD with momentum on digits, and both are faster than AdaGrad",
        "section 6.1; its figure 1",
        (costs_as(shrunk, "Adam", "SGD", "AdaGrad"), word(own[n] == "holds" for n in (0, 1))),
        (
            "with steps that do not shrink: " + costs_as(constant, "Adam", "SGD", "AdaGrad"),
            word(
                [at_most(0.05, constant["Adam"], constant["SGD"])]
                + [not at_most(0.05, constant["AdaGrad"], constant[who]) for who in ("Adam", "SGD")]
            ),
        ),
    ),
    (
        "On sparse data it matches AdaGrad, and both beat SGD by a large margin",
        "section 6.1; its figure 1",
        (
            costs_as(reviews_best, "Adam", "AdaGrad", "SGD"),
            word(own[n] == "holds" for n in (2, 3)),
        ),
        (
            "new reviews wrong: "
            + ", ".join(f"{who} {wrong_reviews[who]:.1f}%" for who in ("Adam", "AdaGrad", "SGD")),
            word(
                [at_most(0.05, wrong_reviews["Adam"], wrong_reviews["AdaGrad"])]
                + [
                    not at_most(0.10, wrong_reviews["SGD"], wrong_reviews[who])
                    for who in ("Adam", "AdaGrad")
                ]
            ),
        ),
    ),
    (
        "It trains a network with dropout better than four other methods",
        "section 6.2; its figure 2",
        (claims["here"][4], own[4]),
        (
            "new digits wrong: " + ", ".join(f"{who} {w:.2f}%" for who, w in wrong_digits.items()),
            word([wrong_digits["Adam"] <= wrong_digits.min() + 0.1]),
        ),
    ),
    (
        "It needs little tuning, and its usual settings are good",
        "abstract; its algorithm 1",
        (claims["here"][5], own[5]),
        (
            f"{good['Adam']} of 40 step sizes are good with Adam, {next_good} with the next method",
            word([good["Adam"] > next_good + 1]),
        ),
    ),
    (
        "It does not matter how the gradients are scaled",
        "abstract; section 2.1",
        (claims["here"][6], own[6]),
        NOTHING,
    ),
    (
        "Its correction is needed when beta2 is close to 1",
        "section 6.4; its figure 4",
        (claims["here"][7], own[7]),
        NOTHING,
    ),
    (
        "It gets there on every convex problem",
        "abstract; section 4, a proof",
        NOTHING,
        (
            f"not on Reddi's: after a million steps it still pays {adam_paid.min():.2f} to "
            f"{adam_paid.max():.2f} too much per step",
            word(share <= 0.5 for share in adam_fell),
        ),
    ),
    (
        "It trains convolutional networks far faster than AdaGrad",
        "section 6.3; its figure 3",
        NOTHING,
        NOTHING,
    ),
    ("It is faster than the quasi-Newton method SFO", "section 6.2", NOTHING, NOTHING),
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
| Adam matches SGD with momentum on digits, and both are faster than AdaGrad | section 6.1; its figure 1 | Adam 0.245, SGD 0.245, AdaGrad 0.297 | holds | with steps that do not shrink: Adam 0.248, SGD 0.249, AdaGrad 0.246 | in part |
| On sparse data it matches AdaGrad, and both beat SGD by a large margin | section 6.1; its figure 1 | Adam 0.251, AdaGrad 0.252, SGD 0.261 | in part | new reviews wrong: Adam 11.4%, AdaGrad 11.4%, SGD 11.4% | in part |
| It trains a network with dropout better than four other methods | section 6.2; its figure 2 | AdaGrad 0.028, Adam 0.029, AdaDelta 0.038, RMSProp 0.041, SGD 0.041 | in part | new digits wrong: AdaGrad 1.62%, Adam 1.62%, AdaDelta 1.63%, RMSProp 1.75%, SGD 1.71% | holds |
| It needs little tuning, and its usual settings are good | abstract; its algorithm 1 | their cost against Adam's best step size: +1% on digits, +3% on reviews, +60% on network | in part | 11 of 40 step sizes are good with Adam, 10 with the next method | does not hold |
| It does not matter how the gradients are scaled | abstract; section 2.1 | cost +0.00% with factors of 0.01 to 100; SGD's +105% | holds |  | not tested |
| Its correction is needed when beta2 is close to 1 | section 6.4; its figure 4 | at 0.9999, 3 of 5 step sizes end within 10% of the best with it, 1 without; best cost 114.9 and 122.6 | holds |  | not tested |
| It gets there on every convex problem | abstract; section 4, a proof |  | not tested | not on Reddi's: after a million steps it still pays 0.10 to 0.26 too much per step | does not hold |
| It trains convolutional networks far faster than AdaGrad | section 6.3; its figure 3 |  | not tested |  | not tested |
| It is faster than the quasi-Newton method SFO | section 6.2 |  | not tested |  | not tested |

## Use it

- **Your own data.** `fit_linear((x, y), (x_new, y_new), "Adam", passes=20)` trains a logistic
  regression at ten step sizes at once, with steps that shrink and without. `x` is an array or a
  sparse matrix of 32-bit floats with a row for each example, `y` whole numbers from 0.
- **Your own method.** Write it as the ones in *Five ways to take a step*, add it to `METHODS`,
  and pass its name.
- **Before you compare methods**, look at what the step size does over time as well as at its
  value. Search both for every method, or the comparison may be about the schedule.
- **If your gradients are tiny**, not far above epsilon's 0.00000001, make epsilon smaller or scale
  them up.
- **Cite the paper** for the method: Kingma and Ba, *Adam: A Method for Stochastic Optimization*,
  ICLR 2015. Cite this notebook for the check.

*Data: MNIST, by LeCun, Cortes and Burges, from the copy PyTorch uses; the
[Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/) (Maas et al., 2011)
from [Stanford NLP's copy](https://huggingface.co/datasets/stanfordnlp/imdb) on Hugging Face.*
