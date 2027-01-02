# Adam and AMSGrad, rebuilt

Sashank Reddi, Satyen Kale and Sanjiv Kumar, ICLR 2018 ([paper](https://arxiv.org/abs/1904.09237)).

Adam teaches most neural networks. *On the Convergence of Adam and Beyond* found a mistake in the
proof that it always gets to the best point, and built a problem with one number to learn where it
walks to the worst one. Its fix, AMSGrad, is one line long. The paper won one of the
conference's best paper awards.

This notebook walks the paper's two small problems for millions of steps, asks whether the Adam that
people use every day is safe, and compares the two rules on digits and photos.

**What came out**

- **Adam does walk to the worst point**, with every size of step, and AMSGrad to the best one.
- **Everyday Adam is not safe either.** With its usual memory of a thousand steps it still ends at
  the worst point if one slope in 101 is large, or fewer. A longer memory mends it, as others have
  since proved, but the memory needed grows much faster than the wait between large slopes.
- **For real networks the gain is small.** On digits the two are close, and each wins somewhere. On
  photos both fit equally well, and once they start to learn by heart, AMSGrad gets worse on new
  photos more slowly.

That Adam gets there once it remembers for long enough was shown by
[Zhang and others (NeurIPS 2022)](https://arxiv.org/abs/2208.09632).

## Read the digits and the photos

<sub>**kind** python</sub>

```python
# @name Read the digits and the photos
# @fetch digits_train https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz
# @fetch digits_train_labels https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz
# @fetch digits_test https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz
# @fetch digits_test_labels https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz
# @fetch photos_train https://huggingface.co/datasets/uoft-cs/cifar10/resolve/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text/train-00000-of-00001.parquet
# @fetch photos_test https://huggingface.co/datasets/uoft-cs/cifar10/resolve/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text/test-00000-of-00001.parquet
import gzip
import io

import numpy as np
import pandas as pd
from PIL import Image


def numbers(path, header):
    return np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8, offset=header)


def read_digits(images, labels):
    """Each digit is a row of 784 pixels from 0 to 1."""
    return (numbers(images, 16).reshape(-1, 784) / 255).astype("f4"), numbers(labels, 8).astype(int)


def read_photos(path):
    table = pd.read_parquet(path)
    photos = np.stack([np.asarray(Image.open(io.BytesIO(p["bytes"]))) for p in table["img"]])
    return photos.astype("f4") / 64 - 2, table["label"].to_numpy()


pictures = {
    "digits": {
        "learn": read_digits(digits_train, digits_train_labels),
        "test": read_digits(digits_test, digits_test_labels),
    },
    "photos": {"learn": read_photos(photos_train), "test": read_photos(photos_test)},
}
pd.DataFrame(
    [
        {"pictures": name, "to learn from": len(d["learn"][1]), "to test on": len(d["test"][1])}
        for name, d in pictures.items()
    ]
)
```

**Output**

| pictures | to learn from | to test on |
| --- | --- | --- |
| digits | 60000 | 10000 |
| photos | 50000 | 10000 |

## Adam walks to the wrong end

Adam divides each step by how large the slopes have been of late. That "of late" is the trouble.
Say one slope in 101 is large and points the right way, and the other 100 are small and point the
wrong way. Adam takes one careful step forward, soon forgets how large that slope was, and takes
100 bold steps back.

The paper builds just this: a number between -1 and 1, whose slope is 1010 once in 101 steps and
-10 otherwise. All together they push toward -1. In a second problem the large slope comes by
chance, once in a hundred steps. **AMSGrad**, the paper's fix, divides by the largest average it has
ever seen. **AdamNC** lets Adam's memory grow with the number of steps.

## One number, pushed the wrong way

<sub>**kind** python</sub>

```python
# @name One number, pushed the wrong way
import numba
import numpy as np
import pandas as pd

RULES = ("Adam", "AMSGrad", "AdamNC")


@numba.njit
def walk(rule, slopes, memory, size, corrected=False, looks=1000):
    """One number between -1 and 1, moved by 0 Adam, 1 AMSGrad or 2 AdamNC. Each slope is what the
    loss rises with the number, so the best place is -1 if they add up to more than 0. Gives where
    the number is, and the average regret: how much worse it did than -1 would have."""
    x, mean, square, largest, lost = 1e-9, 0.0, 0.0, 0.0, 0.0
    steps = len(slopes)
    places, regrets = np.empty(looks), np.empty(looks)
    every = steps // looks
    for t in range(1, steps + 1):
        slope = slopes[t - 1]
        lost += slope * (x + 1)
        keep = 1 - 1 / t if rule == 2 else memory
        mean = 0.9 * mean + 0.1 * slope
        square = keep * square + (1 - keep) * slope**2
        largest = max(largest, square)
        by = largest if rule == 1 else square
        step = size / t**0.5
        if corrected:
            step *= (1 - memory**t) ** 0.5 / (1 - 0.9**t)
        x = min(1.0, max(-1.0, x - step * mean / by**0.5))
        if t % every == 0:
            places[t // every - 1], regrets[t // every - 1] = x, lost / t
    return places, regrets


def in_turn(steps):
    """A slope of 1010 once in 101 steps, and -10 in the others. They add up to +10."""
    return np.where(np.arange(1, steps + 1) % 101 == 1, 1010.0, -10.0)


def by_chance(steps, seed):
    """The same, but the large slope comes at random, once in a hundred steps on average."""
    return np.where(np.random.default_rng(seed).random(steps) < 0.01, 1010.0, -10.0)
```

## The paper's two problems

<sub>**kind** python</sub>

```python
# @name The paper's two problems
# @timeout 3600
TURNS, CHANCES = 7_000_000, 10_000_000
SIZES = (0.1, 0.3, 1.0, 3.0, 10.0)  # The paper does not say how large its steps are.


def last_tenth(values):
    return float(values[-len(values) // 10 :].mean())


turned = {
    (name, size): walk(number, in_turn(TURNS), 0.99, size)
    for number, name in enumerate(RULES)
    for size in SIZES
}
chanced = {
    (name, size): [walk(number, by_chance(CHANCES, seed), 0.99, size) for seed in range(10)]
    for number, name in enumerate(RULES)
    for size in SIZES
}
worst = pd.DataFrame(
    [
        {
            "rule": name,
            "step size": size,
            "in turn: ends at": last_tenth(turned[name, size][0]),
            "average regret": turned[name, size][1][-1],
            "its fall in the last tenth, %": 100
            * (1 - turned[name, size][1][-1] / turned[name, size][1][-len(places) // 10]),
            "by chance: ends at, lowest": min(last_tenth(p) for p, _ in chanced[name, size]),
            "highest": max(last_tenth(p) for p, _ in chanced[name, size]),
        }
        for (name, size), (places, _) in turned.items()
    ]
)
worst.round(3)
```

**Output**

| rule | step size | in turn: ends at | average regret | its fall in the last tenth, % | by chance: ends at, lowest | highest |
| --- | --- | --- | --- | --- | --- | --- |
| Adam | 0.1 | 1 | 0.2 | 0.08 | 0.999 | 1 |
| Adam | 0.3 | 1 | 0.205 | 0.231 | 0.998 | 0.999 |
| Adam | 1 | 0.999 | 0.221 | 0.604 | 0.995 | 0.997 |
| Adam | 3 | 0.997 | 0.266 | 1.39 | 0.984 | 0.992 |
| Adam | 10 | 0.988 | 0.423 | 2.779 | 0.948 | 0.972 |
| AMSGrad | 0.1 | -0.742 | 0.041 | 3.647 | -0.037 | 0.598 |
| AMSGrad | 0.3 | -1 | 0.008 | 5.217 | -0.989 | -0.207 |
| AMSGrad | 1 | -0.999 | 0.025 | 5.154 | -0.984 | -0.921 |
| AMSGrad | 3 | -0.997 | 0.075 | 5.089 | -0.952 | -0.762 |
| AMSGrad | 10 | -0.991 | 0.248 | 5.051 | -0.841 | -0.206 |
| AdamNC | 0.1 | -0.514 | 0.067 | 2.807 | -0.991 | 0.023 |
| AdamNC | 0.3 | -1 | 0.022 | 7.909 | -0.988 | -0.939 |
| AdamNC | 1 | -0.999 | 0.032 | 5.221 | -0.959 | -0.796 |
| AdamNC | 3 | -0.997 | 0.095 | 5.124 | -0.878 | -0.387 |
| AdamNC | 10 | -0.989 | 0.311 | 5.043 | -0.592 | 0.032 |

## The paper's figure 1, again

<sub>**kind** python</sub>

```python
# @name The paper's figure 1, again
import matplotlib.pyplot as plt


def own_best(rule, chance=False):
    """The size of step with the lowest average regret, on one of the two problems."""

    def regret_of(size):
        runs = chanced[rule, size] if chance else [turned[rule, size]]
        return np.mean([regrets[-1] for _, regrets in runs])

    return min(SIZES, key=regret_of)


def draw_worst():
    plt.style.use("strata")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    shown = {"Adam": "C1", "AMSGrad": "C0", "AdamNC": "C2"}
    for rule, color in shown.items():
        places, regrets = turned[rule, own_best(rule)]
        steps = np.linspace(0, TURNS / 1e6, len(places) + 1)[1:]
        axes[0].plot(steps, regrets, color=color, label=rule)
        axes[1].plot(steps, places, color=color)
        places = chanced[rule, own_best(rule, chance=True)][0][0]
        axes[2].plot(np.linspace(0, CHANCES / 1e6, len(places) + 1)[1:], places, color=color, lw=1)
    axes[0].set(title="In turn: average regret", ylim=0, xlabel="million steps")
    axes[1].set(title="In turn: where the number is", ylim=(-1.1, 1.1), xlabel="million steps")
    axes[2].set(title="By chance: where it is", ylim=(-1.1, 1.1), xlabel="million steps")
    axes[0].legend()
    return fig


draw_worst()
```

![cell output](results/1.png)

## Is everyday Adam safe?

The paper's examples use 0.99 for beta 2, a memory of about a hundred steps. Most people leave it at
0.999, about a thousand, and use Adam with its correction for the first steps, which the paper
leaves out. Here both are tried, with the large slope rarer and rarer, and with memories of up to a
million steps.

## How long must Adam remember?

<sub>**kind** python</sub>

```python
# @name How long must Adam remember?
# @timeout 3600
MEMORIES = (0.9, 0.99, 0.999, 0.9999, 0.99999, 0.999999)
APART = (11, 101, 1001, 10001)


def rare(steps, apart, seed=None):
    """One large slope in every so many steps, the first of them or any one, and -10 in the others.
    They add up to +10, as in the paper."""
    if seed is None:
        large = np.arange(1, steps + 1) % apart == 1
    else:
        rounds = steps // apart + 1
        at = np.arange(rounds) * apart + np.random.default_rng(seed).integers(0, apart, rounds)
        large = np.zeros(steps, bool)
        large[at[at < steps]] = True
    return np.where(large, 10.0 * apart, -10.0)


remembered = pd.DataFrame(
    [
        {
            "one large slope in": apart,
            "beta 2": memory,
            "remembers about": round(1 / (1 - memory)),
            "ends at, the first": last_tenth(walk(0, rare(TURNS, apart), memory, 1.0)[0]),
            "any one of them": np.mean(
                [last_tenth(walk(0, rare(TURNS, apart, s), memory, 1.0)[0]) for s in range(5)]
            ),
            "with Adam's correction": last_tenth(walk(0, rare(TURNS, apart), memory, 1.0, True)[0]),
            "with steps a tenth as large": last_tenth(walk(0, rare(TURNS, apart), memory, 0.1)[0]),
        }
        for apart in APART
        for memory in MEMORIES
    ]
)
remembered.round(dict.fromkeys(remembered.columns[3:], 3))
```

**Output**

| one large slope in | beta 2 | remembers about | ends at, the first | any one of them | with Adam's correction | with steps a tenth as large |
| --- | --- | --- | --- | --- | --- | --- |
| 11 | 0.9 | 10 | -1 | -0.999 | -1 | -1 |
| 11 | 0.99 | 100 | -1 | -1 | -1 | -1 |
| 11 | 0.999 | 1000 | -1 | -1 | -1 | -1 |
| 11 | 0.9999 | 10000 | -1 | -1 | -1 | -1 |
| 11 | 1 | 100000 | -1 | -1 | -1 | -1 |
| 11 | 1 | 1000000 | -1 | -1 | -1 | -1 |
| 101 | 0.9 | 10 | 1 | 1 | 1 | 1 |
| 101 | 0.99 | 100 | 0.999 | 0.998 | 0.999 | 1 |
| 101 | 0.999 | 1000 | 0.998 | 0.997 | 0.998 | -0.253 |
| 101 | 0.9999 | 10000 | -0.999 | -0.997 | -0.999 | -0.758 |
| 101 | 1 | 100000 | -0.999 | -0.997 | -0.999 | -0.258 |
| 101 | 1 | 1000000 | -0.999 | -0.997 | -0.999 | -0.806 |
| 1001 | 0.9 | 10 | 1 | 1 | 1 | 1 |
| 1001 | 0.99 | 100 | 0.999 | 0.999 | 0.999 | 1 |
| 1001 | 0.999 | 1000 | 0.994 | 0.995 | 0.994 | 0.999 |
| 1001 | 0.9999 | 10000 | 0.992 | 0.99 | 0.992 | -0.208 |
| 1001 | 1 | 100000 | 0.719 | 0.558 | 0.118 | 0.321 |
| 1001 | 1 | 1000000 | 0.279 | 0.061 | -0.197 | 0.323 |
| 10001 | 0.9 | 10 | 1 | 1 | 1 | 1 |
| 10001 | 0.99 | 100 | 1 | 1 | 1 | 1 |

*…showing 20 of 24 rows*

## Does it matter for real networks?

The paper's claim that users care about is this one: that AMSGrad also learns better on digits and
photos. As in the paper, each rule gets its own best size of step and beta 2, by the loss on what it
learns from, and then starts anew five times.

## Adam and AMSGrad, for networks

<sub>**kind** python</sub>

```python
# @name Adam and AMSGrad, for networks
from functools import partial

import jax
import jax.numpy as jnp


def start(seed, shapes):
    """First weights drawn as He and others do. The last layer starts at 0."""
    keys = jax.random.split(jax.random.key(seed), len(shapes))
    net = []
    for depth, (key, shape) in enumerate(zip(keys, shapes, strict=True)):
        wide = (2 / np.prod(shape[:-1])) ** 0.5 if depth < len(shapes) - 1 else 0.0
        net.append((wide * jax.random.normal(key, shape), jnp.zeros(shape[-1])))
    return net


def patches(x):
    """Every second place with its eight neighbours, side by side: a convolution that halves the
    picture is then one multiplication."""
    x = jnp.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    size = (x.shape[1] - 1) // 2
    return jnp.concatenate(
        [x[:, a : a + 2 * size : 2, b : b + 2 * size : 2] for a in range(3) for b in range(3)],
        axis=-1,
    )


def run(net, x):
    """The scores of the ten answers. While a layer's weights fit nine neighbours, it looks at
    the photo in patches, and after that at all of it at once."""
    for depth, (weights, shift) in enumerate(net):
        if x.ndim == 4 and len(weights) == 9 * x.shape[-1]:
            x = patches(x)
        else:
            x = x.reshape(len(x), -1)
        x = x @ weights + shift
        if depth < len(net) - 1:
            x = jax.nn.relu(x)
    return x


def loss(net, x, y):
    return -jax.nn.log_softmax(run(net, x))[jnp.arange(len(y)), y].mean()


@partial(jax.jit, static_argnames="keep_largest")
def one_step(state, x, y, size, memory, keep_largest):
    """Both divide the average slope by the root of the average squared slope. AMSGrad divides by
    the largest that this average has ever been."""
    net, mean, square, largest = state
    slope = jax.grad(loss)(net, x, y)
    mean = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, mean, slope)
    square = jax.tree.map(lambda v, g: memory * v + (1 - memory) * g**2, square, slope)
    largest = jax.tree.map(jnp.maximum, largest, square)
    by = largest if keep_largest else square
    net = jax.tree.map(lambda w, m, v: w - size * m / (jnp.sqrt(v) + 1e-8), net, mean, by)
    return net, mean, square, largest


average_loss = jax.jit(loss)


def cost(net, x, y):
    """The average loss on these pictures, 2,500 at a time, each done before the next begins."""
    some = range(0, len(y), 2500)
    return np.mean([float(average_loss(net, x[n : n + 2500], y[n : n + 2500])) for n in some])


def learn(name, memory, size, seed, shapes, parts, steps, shrink, looks=1):
    """Learn from 128 pictures at a time, with steps that shrink as one over the root of their
    number or not. Gives the losses on the pictures learned from and on new ones at each look."""
    x, y = parts["learn"]
    draw = np.random.default_rng(seed)
    net = start(seed, shapes)
    state = (net, *(jax.tree.map(jnp.zeros_like, net) for _ in range(3)))
    seen = []
    for step in range(1, steps + 1):
        some = draw.integers(0, len(y), 128)
        now = size / step**0.5 if shrink else size
        state = one_step(state, x[some], y[some], now, memory, name == "AMSGrad")
        if step % (steps // looks) == 0:
            seen.append((cost(state[0], *parts["learn"]), cost(state[0], *parts["test"])))
    return np.array(seen)
```

## Every setting, on digits

<sub>**kind** python</sub>

```python
# @name Every setting, on digits
# @timeout 3600
from concurrent.futures import ThreadPoolExecutor

DIGIT_STEPS = 5000
# What learns: the layers, whether the steps shrink, and the sizes of step that are tried.
LEARNERS = {
    "logistic regression": (((784, 10),), True, (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)),
    "a network": (((784, 100), (100, 10)), False, (0.0003, 0.001, 0.003, 0.01, 0.03)),
}


def side_by_side(job, jobs):
    """Four at a time, one on each core."""
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(lambda one: job(*one), jobs))


def try_digits(what, name, memory, size, seed, looks=1):
    shapes, shrink, _ = LEARNERS[what]
    return learn(name, memory, size, seed, shapes, pictures["digits"], DIGIT_STEPS, shrink, looks)


SETTINGS = [
    (what, name, memory, size)
    for what, (_, _, sizes) in LEARNERS.items()
    for name in ("Adam", "AMSGrad")
    for memory in (0.99, 0.999)
    for size in sizes
]
ends = side_by_side(try_digits, [(*one, seed) for one in SETTINGS for seed in (100, 101)])
tried = pd.DataFrame(
    [
        (*one, float(a[-1, 0] + b[-1, 0]) / 2)
        for one, a, b in zip(SETTINGS, ends[::2], ends[1::2], strict=True)
    ],
    columns=["what", "rule", "beta 2", "step size", "training loss"],
)
tried.pivot(index=["what", "rule", "beta 2"], columns="step size", values="training loss").round(
    4
).reset_index()
```

**Output**

| what | rule | beta 2 | 0.0003 | 0.001 | 0.003 | 0.01 | 0.03 | 0.1 | 0.3 | 1.0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| a network | AMSGrad | 0.99 | 0.1599 | 0.061 | 0.0173 | 0.0152 | 0.1028 |  |  |  |
| a network | AMSGrad | 0.999 | 0.1128 | 0.0301 | 0.0069 | 0.0836 | 0.4041 |  |  |  |
| a network | Adam | 0.99 | 0.1247 | 0.0369 | 0.0166 | 0.0447 | 0.1672 |  |  |  |
| a network | Adam | 0.999 | 0.1074 | 0.0268 | 0.0115 | 0.0762 | 0.4023 |  |  |  |
| logistic regression | AMSGrad | 0.99 |  |  | 0.3974 | 0.2992 | 0.2643 | 0.2466 | 0.2522 | 0.4039 |
| logistic regression | AMSGrad | 0.999 |  |  | 0.3261 | 0.2749 | 0.2549 | 0.2914 | 0.6007 | 1.935 |
| logistic regression | Adam | 0.99 |  |  | 0.3541 | 0.2856 | 0.2571 | 0.2424 | 0.2433 | 0.318 |
| logistic regression | Adam | 0.999 |  |  | 0.325 | 0.2744 | 0.2544 | 0.2883 | 0.5882 | 1.902 |

## Each at its best, from five new starts

<sub>**kind** python</sub>

```python
# @name Each at its best, from five new starts
# @timeout 3600
best = tried.loc[tried.groupby(["what", "rule"])["training loss"].idxmin()]
jobs = [
    (row["what"], row["rule"], row["beta 2"], row["step size"], seed, 50)
    for _, row in best.iterrows()
    for seed in range(5)
]
curves = {
    job[:2] + (job[4],): seen
    for job, seen in zip(jobs, side_by_side(try_digits, jobs), strict=True)
}


def ahead(curves, what, which, at=-1):
    """How far Adam's loss is above AMSGrad's from the same start, and the standard error."""
    away = [
        curves[what, "Adam", s][at, which] - curves[what, "AMSGrad", s][at, which]
        for w, rule, s in curves
        if (w, rule) == (what, "Adam")
    ]
    return float(np.mean(away)), float(np.std(away, ddof=1) / len(away) ** 0.5)


def compare(curves, chosen):
    rows = []
    for _, row in chosen.iterrows():
        last = np.array(
            [seen[-1] for (w, r, _), seen in curves.items() if (w, r) == (row["what"], row["rule"])]
        )
        rows.append(
            dict(row.drop("training loss"))
            | {"training loss": last[:, 0].mean(), "test loss": last[:, 1].mean()}
        )
    return pd.DataFrame(rows)


compare(curves, best).round(4)
```

**Output**

| what | rule | beta 2 | step size | training loss | test loss |
| --- | --- | --- | --- | --- | --- |
| a network | AMSGrad | 0.999 | 0.003 | 0.009 | 0.0866 |
| a network | Adam | 0.999 | 0.003 | 0.0133 | 0.0993 |
| logistic regression | AMSGrad | 0.99 | 0.1 | 0.2449 | 0.2677 |
| logistic regression | Adam | 0.99 | 0.1 | 0.2409 | 0.2708 |

## Every setting, on photos

<sub>**kind** python</sub>

```python
# @name Every setting, on photos
# @timeout 7200
PHOTO_LAYERS = ((27, 32), (288, 32), (2048, 64), (64, 10))
PHOTO_STEPS = 6000


def try_photos(what, name, memory, size, seed, looks=1):
    return learn(
        name, memory, size, seed, PHOTO_LAYERS, pictures["photos"], PHOTO_STEPS, False, looks
    )


PHOTO_SETTINGS = [
    ("photos", name, memory, size)
    for name in ("Adam", "AMSGrad")
    for memory in (0.99, 0.999)
    for size in (0.0005, 0.001, 0.002, 0.004, 0.008)
]
photo_ends = side_by_side(try_photos, [(*one, 100) for one in PHOTO_SETTINGS])
photo_tried = pd.DataFrame(
    [(*one, float(seen[-1, 0])) for one, seen in zip(PHOTO_SETTINGS, photo_ends, strict=True)],
    columns=["what", "rule", "beta 2", "step size", "training loss"],
)
photo_tried.pivot_table(
    index=["rule", "beta 2"], columns="step size", values="training loss"
).round(4).reset_index()
```

**Output**

| rule | beta 2 | 0.0005 | 0.001 | 0.002 | 0.004 | 0.008 |
| --- | --- | --- | --- | --- | --- | --- |
| AMSGrad | 0.99 | 0.6485 | 0.3746 | 0.2769 | 0.3053 | 0.6086 |
| AMSGrad | 0.999 | 0.494 | 0.2944 | 0.5861 | 0.8707 | 2.303 |
| Adam | 0.99 | 0.5886 | 0.3386 | 0.2718 | 0.3185 | 0.7045 |
| Adam | 0.999 | 0.4856 | 0.2869 | 0.5906 | 0.8266 | 2.303 |

## Photos, with a smaller network than the paper's

<sub>**kind** python</sub>

```python
# @name Photos, with a smaller network than the paper's
# @timeout 7200
photo_best = photo_tried.loc[photo_tried.groupby("rule")["training loss"].idxmin()]
photo_jobs = [
    ("photos", row["rule"], row["beta 2"], row["step size"], seed, 20)
    for _, row in photo_best.iterrows()
    for seed in range(4)
]
photo_curves = {
    job[:2] + (job[4],): seen
    for job, seen in zip(photo_jobs, side_by_side(try_photos, photo_jobs), strict=True)
}
compare(photo_curves, photo_best).round(4)
```

**Output**

| what | rule | beta 2 | step size | training loss | test loss |
| --- | --- | --- | --- | --- | --- |
| photos | AMSGrad | 0.99 | 0.002 | 0.2734 | 1.802 |
| photos | Adam | 0.99 | 0.002 | 0.2713 | 1.941 |

## Digits and photos, step by step

<sub>**kind** python</sub>

```python
# @name Digits and photos, step by step
def draw_curves():
    plt.style.use("strata")
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained", sharex="col")
    sets = [("logistic regression", curves), ("a network", curves), ("photos", photo_curves)]
    for column, (what, some) in enumerate(sets):
        for rule, color in (("Adam", "C1"), ("AMSGrad", "C0")):
            seen = np.array([one for (w, r, _), one in some.items() if (w, r) == (what, rule)])
            last = PHOTO_STEPS if what == "photos" else DIGIT_STEPS
            steps = np.linspace(0, last, seen.shape[1] + 1)[1:]
            for row in range(2):
                axes[row, column].plot(steps, seen[:, :, row].mean(axis=0), color=color, label=rule)
        name = {"photos": "photos, a small network"}.get(what, f"digits, {what}")
        axes[0, column].set_title(name)
        axes[1, column].set_xlabel("step")
    axes[0, 0].set_ylabel("training loss")
    axes[1, 0].set_ylabel("loss on new pictures")
    axes[0, 0].legend()
    return fig


draw_curves()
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


def clearly(gap):
    return gap[0] > 2 * gap[1]


def told(some, chosen, what):
    """Both losses of both rules, in words, and how far Adam's are above."""
    table = compare(some, chosen[chosen["what"] == what]).set_index("rule")
    return "; ".join(
        f"{name} {table.loc['AMSGrad', name]:.4f}, Adam {table.loc['Adam', name]:.4f} "
        f"(apart {gap:+.4f}, standard error {error:.4f})"
        for name, (gap, error) in (
            ("training loss", ahead(some, what, 0)),
            ("test loss", ahead(some, what, 1)),
        )
    )


# Each rule with the size of step that is best for it on that problem.
in_turn_end = {rule: last_tenth(turned[rule, own_best(rule)][0]) for rule in RULES}
regret = {rule: turned[rule, own_best(rule)][1] for rule in RULES}
by_chance_end = {
    rule: np.array([last_tenth(p) for p, _ in chanced[rule, own_best(rule, chance=True)]])
    for rule in RULES
}
all_sizes = [last_tenth(turned["Adam", one][0]) for one in SIZES]
amsgrad_worst = max(last_tenth(p) for one in SIZES for p, _ in chanced["AMSGrad", one])

spread = (
    tried[tried["what"] == "logistic regression"].groupby("rule")["training loss"].std().to_dict()
)
fall = 1 - regret["Adam"][-1] / regret["Adam"][-len(regret["Adam"]) // 10]
claims = pd.DataFrame(
    [
        (
            "On a simple convex problem Adam ends up at the worst point",
            f"at {in_turn_end['Adam']:.3f}, where 1 is the worst, and at {min(all_sizes):.3f} or "
            f"more with every size of step; average regret {regret['Adam'][-1]:.2f}",
            word([in_turn_end["Adam"] > 0.9, fall < 0.1]),
        ),
        (
            "So it does when the large slope comes by chance",
            f"at {by_chance_end['Adam'].min():.3f} or more in ten runs",
            word([(by_chance_end["Adam"] > 0.9).sum() >= 9]),
        ),
        (
            "AMSGrad gets to the best point on both",
            f"at {in_turn_end['AMSGrad']:.3f}, average regret {regret['AMSGrad'][-1]:.3f}; by chance "
            f"between {by_chance_end['AMSGrad'].min():.2f} and {by_chance_end['AMSGrad'].max():.2f}, "
            f"and as high as {amsgrad_worst:.2f} with another size of step",
            word(
                [
                    in_turn_end["AMSGrad"] < -0.9,
                    regret["AMSGrad"][-1] < regret["Adam"][-1] / 10,
                    (by_chance_end["AMSGrad"] < -0.8).sum() >= 9,
                ]
            ),
        ),
        (
            "Adam whose memory grows (AdamNC) gets there too",
            f"at {in_turn_end['AdamNC']:.3f}; by chance between {by_chance_end['AdamNC'].min():.2f} "
            f"and {by_chance_end['AdamNC'].max():.2f}",
            word([in_turn_end["AdamNC"] < -0.9, (by_chance_end["AdamNC"] < -0.9).sum() >= 9]),
        ),
        (
            "On logistic regression with digits AMSGrad does better on both losses",
            told(curves, best, "logistic regression"),
            word(clearly(ahead(curves, "logistic regression", which)) for which in (0, 1)),
        ),
        (
            "It depends less on its settings there",
            f"spread of the training loss over all settings: AMSGrad {spread['AMSGrad']:.3f}, Adam "
            f"{spread['Adam']:.3f}",
            word([spread["AMSGrad"] < spread["Adam"]]),
        ),
        (
            "On a network for digits it does better",
            told(curves, best, "a network"),
            word(clearly(ahead(curves, "a network", which)) for which in (0, 1)),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
```

**Output**

| the paper says | here | verdict |
| --- | --- | --- |
| On a simple convex problem Adam ends up at the worst point | at 1.000, where 1 is the worst, and at 0.988 or more with every size of step; average regret 0.20 | holds |
| So it does when the large slope comes by chance | at 0.948 or more in ten runs | holds |
| AMSGrad gets to the best point on both | at -1.000, average regret 0.008; by chance between -0.98 and -0.92, and as high as 0.60 with another size of step | holds |
| Adam whose memory grows (AdamNC) gets there too | at -1.000; by chance between -0.96 and -0.80 | in part |
| On logistic regression with digits AMSGrad does better on both losses | training loss 0.2449, Adam 0.2409 (apart -0.0040, standard error 0.0005); test loss 0.2677, Adam 0.2708 (apart +0.0030, standard error 0.0004) | in part |
| It depends less on its settings there | spread of the training loss over all settings: AMSGrad 0.475, Adam 0.468 | does not hold |
| On a network for digits it does better | training loss 0.0090, Adam 0.0133 (apart +0.0043, standard error 0.0009); test loss 0.0866, Adam 0.0993 (apart +0.0127, standard error 0.0034) | holds |

## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. Some things were
settled later, or need a word:

- The paper does not say how large its steps are on the two small problems. Five sizes are tried,
  and each rule gets the one with the lowest average regret, on each problem by itself. Adam fails
  with all five. AMSGrad is at the best point in all ten runs by chance with only one of them, 1,
  and the others leave it short.
- By chance, AMSGrad has to end below -0.8 and AdamNC below -0.9. The first mark was read off the
  paper's own curve, before any run. AdamNC, which has no such curve, got the stricter one. Two of
  its ten runs miss it, one by a hair and one at -0.80.
- It does not say for how long its networks learn either. Here it is 5,000 steps on digits, and
  6,000 on photos.
- The paper's network for photos has wider layers, and would take a day here. Ours is smaller, so
  its result is listed beyond the paper's setup.

Its theorems are proofs, and are not tested here. A cell that says *not tested* is one where there
was nothing simple to add.

## The main claims, tested

<sub>**kind** python</sub>

```python
# @name The main claims, tested
NOTHING = ("", "not tested")
usual = remembered[remembered["beta 2"] == 0.999].set_index("one large slope in")
everyday = usual["with Adam's correction"]
MAIN = [
    (
        0,
        "abstract; section 5; figure 1",
        (
            "everyday Adam, which remembers ten times as long and corrects its start: ends at "
            + ", ".join(f"{end:.2f} (one in {apart:,})" for apart, end in everyday.items()),
            word(everyday > 0.9),
        ),
    ),
    (1, "section 5; figure 1", NOTHING),
    (2, "abstract; section 5; figure 1", NOTHING),
    (3, "section 5.1; appendix", NOTHING),
    (4, "section 5; figure 2", NOTHING),
    (5, "section 5", NOTHING),
    (6, "section 5; figure 2", NOTHING),
]
main_claims = pd.DataFrame(
    [
        (claims["the paper says"][n], where, claims["here"][n], claims["verdict"][n], *beyond)
        for n, where, beyond in MAIN
    ]
    + [
        (
            "On small photos it does considerably better",
            "section 5; figure 2",
            *NOTHING,
            "a smaller network, 6,000 steps: " + told(photo_curves, photo_best, "photos"),
            word(clearly(ahead(photo_curves, "photos", which)) for which in (0, 1)),
        )
    ],
    columns=["main claim", "where", "on its own setup", "there", "beyond it", "beyond"],
)
main_claims
```

**Output**

| main claim | where | on its own setup | there | beyond it | beyond |
| --- | --- | --- | --- | --- | --- |
| On a simple convex problem Adam ends up at the worst point | abstract; section 5; figure 1 | at 1.000, where 1 is the worst, and at 0.988 or more with every size of step; average regret 0.20 | holds | everyday Adam, which remembers ten times as long and corrects its start: ends at -1.00 (one in 11), 1.00 (one in 101), 0.99 (one in 1,001), 1.00 (one in 10,001) | in part |
| So it does when the large slope comes by chance | section 5; figure 1 | at 0.948 or more in ten runs | holds |  | not tested |
| AMSGrad gets to the best point on both | abstract; section 5; figure 1 | at -1.000, average regret 0.008; by chance between -0.98 and -0.92, and as high as 0.60 with another size of step | holds |  | not tested |
| Adam whose memory grows (AdamNC) gets there too | section 5.1; appendix | at -1.000; by chance between -0.96 and -0.80 | in part |  | not tested |
| On logistic regression with digits AMSGrad does better on both losses | section 5; figure 2 | training loss 0.2449, Adam 0.2409 (apart -0.0040, standard error 0.0005); test loss 0.2677, Adam 0.2708 (apart +0.0030, standard error 0.0004) | in part |  | not tested |
| It depends less on its settings there | section 5 | spread of the training loss over all settings: AMSGrad 0.475, Adam 0.468 | does not hold |  | not tested |
| On a network for digits it does better | section 5; figure 2 | training loss 0.0090, Adam 0.0133 (apart +0.0043, standard error 0.0009); test loss 0.0866, Adam 0.0993 (apart +0.0127, standard error 0.0034) | holds |  | not tested |
| On small photos it does considerably better | section 5; figure 2 |  | not tested | a smaller network, 6,000 steps: training loss 0.2734, Adam 0.2713 (apart -0.0021, standard error 0.0137); test loss 1.8016, Adam 1.9409 (apart +0.1393, standard error 0.0368) | in part |

## Use it

- **Adam is still a good first choice.** What breaks it is a slope that is large and rare, so rare
  that Adam has forgotten the last one.
- **If yours are like that, use AMSGrad.** A longer memory also mends it, but it must grow with
  about the square of the wait between large slopes: for one in 1,001 it takes hundreds of thousands
  of steps. In PyTorch that is `torch.optim.Adam(..., amsgrad=True)`.
- **Choose the size of step for each.** With the same size, AMSGrad takes smaller steps, and looks
  better or worse for that reason alone.
- **Cite the paper** for the idea: Reddi, Kale and Kumar, *On the Convergence of Adam and Beyond*,
  ICLR 2018. Cite this notebook for the check.

*Data: [MNIST](https://ossci-datasets.s3.amazonaws.com/mnist/) of LeCun, Cortes and Burges, and
[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) of Krizhevsky, Nair and Hinton.*
