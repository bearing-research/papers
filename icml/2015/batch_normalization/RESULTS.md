# Batch Normalization, rebuilt

Sergey Ioffe and Christian Szegedy, ICML 2015 ([paper](https://arxiv.org/abs/1502.03167)).

As a network learns, what each layer is given keeps changing, because the layers before it change.
*Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift* keeps
it steady: level every neuron's input, over the few examples at hand, to a mean of 0 and a spread of
1. Deep networks then learned many times faster, and nearly every network for pictures has used it
since.

This notebook writes it in a few lines, repeats the paper's test on digits, tries its larger claims
on small photos, and asks why it works.

**What came out**

- **On digits, with well-chosen rates, it is hardly faster.** At the plain network's best rate both
  read 95% right after 2,400 steps. At its own best rate the normalized one needs 1,920. It ends up
  better, with 97.6% right and not 97.2%. At a tenth of the rate it is nearly twice as fast, and the
  curves look like the ones in the paper.
- **It forgives a poor choice.** At 30 times the rate it still gets 96.6%, and the plain network
  only guesses. It also minds less how wide the first weights are.
- **On photos it is faster and better.** It is as good as the plain network ever gets after 5,500
  steps and not 18,500, and then goes on to 76% from 70%. That is three times as fast, and not 14
  times as on ImageNet.
- **Eight layers of sigmoids learn with it**, to 69% right. Without it they only guess.
- **Steady inputs are not why.** Put noise back in after the normalization, at the slow rate, and
  the inputs wander twice as far as in the plain network. It is still far faster.
- **It does not replace dropout here.** With only 5,000 digits to learn from, dropout helps both
  networks by about a point.

That steady inputs are not why it works was shown by
[Santurkar and others (NeurIPS 2018)](https://arxiv.org/abs/1805.11604), whose test with noise is
repeated here. That it needs more than a few examples at a time is from the first author himself
([Ioffe 2017](https://arxiv.org/abs/1702.03275)), and is not tested.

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
    """Each digit is a row of 784 pixels, black or white as in the paper."""
    return (numbers(images, 16).reshape(-1, 784) > 127).astype("f4"), numbers(labels, 8).astype(int)


def read_photos(path):
    table = pd.read_parquet(path)
    photos = np.stack([np.asarray(Image.open(io.BytesIO(p["bytes"]))) for p in table["img"]])
    return photos.astype("f4") / 64 - 2, table["label"].to_numpy()


def in_parts(train, test, held):
    """Hold some pictures back, to choose learning rates on."""
    order = np.random.default_rng(0).permutation(len(train[1]))
    return {
        "learn": tuple(part[order[held:]] for part in train),
        "choose": tuple(part[order[:held]] for part in train),
        "test": test,
    }


digits = in_parts(
    read_digits(digits_train, digits_train_labels),
    read_digits(digits_test, digits_test_labels),
    10000,
)
photos = in_parts(read_photos(photos_train), read_photos(photos_test), 5000)
pd.DataFrame(
    [
        {"pictures": name}
        | {f"to {part}": f"{len(some[1]):,}" for part, some in parts.items()}
        | {"numbers in each": f"{some[0][0].size:,}" for some in [parts["test"]]}
        for name, parts in (("digits", digits), ("photos", photos))
    ]
).rename(
    columns={"to learn": "to learn from", "to choose": "to choose on", "to test": "to test on"}
)
```

**Output**

| pictures | to learn from | to choose on | to test on | numbers in each |
| --- | --- | --- | --- | --- |
| digits | 50,000 | 10,000 | 10,000 | 784 |
| photos | 45,000 | 5,000 | 10,000 | 3,072 |

## Normalize what goes into each layer

For each neuron, take what it is about to receive for the 60 digits at hand. Subtract their mean,
divide by their spread, and then let the network learn a scale and a shift of its own:

$$y = \gamma\,\frac{x - \mu_{\text{batch}}}{\sigma_{\text{batch}}} + \beta$$

When it is used on new digits one at a time, the mean and spread of the digits it learned from take
the place of the batch's. That is all there is to **batch normalization**. The slopes are taken
through the mean and the spread too, which the paper shows to matter.

## A network, with and without normalization

<sub>**kind** python</sub>

```python
# @name A network, with and without normalization
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np


def start(seed, shapes, size, normed):
    """First weights drawn from a bell curve. `size` is how wide it is, or "fitted", as wide as
    Glorot and Bengio (2010) fit it to each layer. A normalized layer also has a stretch."""
    keys = jax.random.split(jax.random.key(seed), len(shapes))
    net = []
    for depth, (key, shape) in enumerate(zip(keys, shapes, strict=True)):
        *reach, coming, going = shape
        wide = (2 / (np.prod(reach) * (coming + going))) ** 0.5 if size == "fitted" else size
        layer = {"weights": wide * jax.random.normal(key, shape), "shift": jnp.zeros(going)}
        if normed and depth < len(shapes) - 1:
            layer["stretch"] = jnp.ones(going)
        net.append(layer)
    return net


def normalize(x, known=None):
    """The paper's idea: give every unit's input mean 0 and variance 1, over this batch, or with
    the mean and variance that are already known. In photos, over all places too."""
    places = tuple(range(x.ndim - 1))
    mean, variance = (x.mean(places), x.var(places)) if known is None else known
    return (x - mean) / jnp.sqrt(variance + 1e-5), (mean, variance)


def disturb(x, key):
    """Santurkar and others' noise: another shift and stretch for each unit in each step, and a
    little more for each picture."""
    keys = jax.random.split(key, 4)
    shift = jax.random.uniform(keys[0], x.shape[-1:], minval=-0.5, maxval=0.5)
    stretch = jax.random.uniform(keys[1], x.shape[-1:], minval=1, maxval=1.25)
    shift += jax.random.uniform(keys[2], x.shape, minval=-0.1, maxval=0.1)
    return (stretch + 0.1 * jax.random.normal(keys[3], x.shape)) * x + shift


def run(net, x, bend, known=None, key=None, noisy=False, drop=0.0):
    """The scores of the ten answers, with what each layer's bends were given, and the means and
    variances used. A layer whose weights have four sides looks at photos, 3 by 3 pixels at a
    time, and where it gets wider it halves the picture."""
    given, used = [], []
    for depth, layer in enumerate(net[:-1]):
        weights = layer["weights"]
        if weights.ndim == 4:
            step = 1 if weights.shape[2] == weights.shape[3] else 2
            sides = ("NHWC", "HWIO", "NHWC")
            x = jax.lax.conv_general_dilated(
                x, weights, (step, step), "SAME", dimension_numbers=sides
            )
        else:
            x = x @ weights
        if "stretch" in layer:
            x, seen = normalize(x, known and known[depth])
            used.append(seen)
            if noisy:
                x = disturb(x, jax.random.fold_in(key, depth))
            x = layer["stretch"] * x
        x = x + layer["shift"]
        given.append(x)
        x = bend(x)
        if key is not None and not noisy:
            kept = jax.random.bernoulli(jax.random.fold_in(key, depth), 1 - drop, x.shape)
            x = jnp.where(kept, x / (1 - drop), 0)
    if x.ndim == 4:
        x = x.mean((1, 2))
    return x @ net[-1]["weights"] + net[-1]["shift"], given, used


@partial(jax.jit, static_argnames=("bend", "noisy", "push"))
def one_step(net, moving, rate, key, x, y, bend, noisy, drop, push):
    def loss(net):
        scores = run(net, x, bend, key=key, noisy=noisy, drop=drop)[0]
        return -jax.nn.log_softmax(scores)[jnp.arange(len(y)), y].mean()

    slope = jax.grad(loss)(net)
    moving = jax.tree.map(lambda m, g: push * m + g, moving, slope)
    return jax.tree.map(lambda w, m: w - rate * m, net, moving), moving


def learn(
    net,
    seed,
    parts,
    steps,
    rate,
    bend=jax.nn.sigmoid,
    *,
    batch=60,
    looks=100,
    noisy=False,
    drop=0.0,
    push=0.0,
    fade=1.0,
):
    """Learn by plain steps down the slope, and hand out the network at each look. `push` keeps
    some of the last move, and `fade` is the share of the rate that is left at the end."""
    x, y = parts["learn"]
    draw = np.random.default_rng(seed)
    key = jax.random.key(seed) if noisy or drop else None
    moving = jax.tree.map(jnp.zeros_like, net)
    for step in range(1, steps + 1):
        chosen = draw.integers(0, len(y), batch)
        some = x[chosen]
        if some.ndim == 4:  # Photos are mirrored half of the time.
            some[: batch // 2] = some[: batch // 2, :, ::-1]
        now = rate * fade ** (step / steps)
        fresh = None if key is None else jax.random.fold_in(key, step)
        net, moving = one_step(net, moving, now, fresh, some, y[chosen], bend, noisy, drop, push)
        if step % (steps // looks) == 0:
            yield step, net


def percent_right(net, parts, part, bend=jax.nn.sigmoid):
    """Right answers in a hundred. A normalized network then uses the means and variances of
    2,000 pictures it learned from, so that an answer does not depend on the other pictures."""
    x, y = parts[part]
    known = run(net, parts["learn"][0][:2000], bend)[2]
    halves = [judge(net, x[n : n + 2500], bend, known) for n in range(0, len(y), 2500)]
    return 100 * float((np.concatenate(halves) == y).mean())


@partial(jax.jit, static_argnames="bend")
def judge(net, x, bend, known):
    return run(net, x, bend, known or None)[0].argmax(axis=1)
```

## The paper's first test: digits

Three layers of 100 sigmoids learn to read digits for 50,000 steps. The paper does not say how fast
they learn, or how wide their first weights are drawn. So every choice is tried first, on digits
held back, and **the best one for the plain network is used for both**. That gives the network
without normalization the better end of the bargain.

One more network gets noise put back in right after the normalization, as
[Santurkar and others](https://arxiv.org/abs/1805.11604) did in 2018. Its inputs wander again. If
steady inputs are what helps, it should lose what it gained. At the slow rate, where there is most
to lose, that is tried once more.

## A learning rate and first weights for each

<sub>**kind** python</sub>

```python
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
```

**Output**

| normalized | first weights | 0.3 | 1.0 | 3.0 | 10.0 |
| --- | --- | --- | --- | --- | --- |
| False | 0.001 | 93.61 | 95.45 | 95.29 | 10.12 |
| False | 0.01 | 94.88 | 95.97 | 95.86 | 10.12 |
| False | 0.1 | 96.8 | 96.99 | 96.64 | 92.14 |
| False | 1 | 91.23 | 93.08 | 94.77 | 10.12 |
| False | fitted | 96.7 | 96.9 | 96.7 | 96.06 |
| True | 0.001 | 96.85 | 97.15 | 96.75 | 96.15 |
| True | 0.01 | 97.24 | 96.98 | 97.1 | 96.97 |
| True | 0.1 | 97 | 97.03 | 97.31 | 96.68 |
| True | 1 | 94.74 | 95.81 | 96.25 | 96.68 |
| True | fitted | 97.05 | 97.24 | 97.23 | 97.11 |

## The paper's test on digits, from five starts

<sub>**kind** python</sub>

```python
# @name The paper's test on digits, from five starts
# @timeout 7200
STARTS = range(5)
plain_best, own_best = best[False], best[True]
# Name: normalized or not, how wide the first weights are drawn, the rate, and noise or not.
KINDS = {
    "plain": (False, plain_best["first weights"], plain_best["rate"], False),
    "normalized": (True, plain_best["first weights"], plain_best["rate"], False),
    "plain, a tenth of the rate": (
        False,
        plain_best["first weights"],
        0.1 * plain_best["rate"],
        False,
    ),
    "normalized, a tenth": (True, plain_best["first weights"], 0.1 * plain_best["rate"], False),
    "plain, 5 times the rate": (False, plain_best["first weights"], 5 * plain_best["rate"], False),
    "normalized, 5 times": (True, plain_best["first weights"], 5 * plain_best["rate"], False),
    "plain, 30 times": (False, plain_best["first weights"], 30 * plain_best["rate"], False),
    "normalized, 30 times": (True, plain_best["first weights"], 30 * plain_best["rate"], False),
    "normalized, its own best": (True, own_best["first weights"], own_best["rate"], False),
    "normalized, then disturbed": (
        True,
        plain_best["first weights"],
        plain_best["rate"],
        True,
    ),
}


def follow(kind, seed):
    """Right answers on new digits every 200 steps, and the 15th, 50th and 85th percentile of
    what each sigmoid of the last layer is given, as in the paper's figure 1."""
    normed, size, rate, noisy = KINDS[kind]
    some = digits["choose"][0][:1000]
    net = start(seed, LAYERS, size, normed)

    def percentiles(net, step):
        key = jax.random.fold_in(jax.random.key(99), step)
        last = run(net, some, jax.nn.sigmoid, key=key if noisy else None, noisy=noisy)[1][-1]
        return np.percentile(last, [15, 50, 85], axis=0)

    right, given = [], [percentiles(net, 0)]
    for step, now in learn(net, seed, digits, 50000, rate, looks=250, noisy=noisy):
        right.append(percent_right(now, digits, "test"))
        given.append(percentiles(now, step))
    return {"kind": kind, "start": seed, "right": np.array(right), "given": np.array(given)}


followed = side_by_side(follow, [(kind, seed) for kind in KINDS for seed in STARTS])


def sooner(right, mark=95):
    """The first step at which so many in a hundred are right."""
    there = np.flatnonzero(np.asarray(right) >= mark)
    return 200 * (there[0] + 1) if len(there) else np.nan


def moved(given):
    """How far the middle and the spread of a sigmoid's inputs get over the whole of learning, on
    average over the layer's 100."""
    low, middle, high = given.transpose(1, 0, 2)
    return [float(np.ptp(one, axis=0).mean()) for one in (middle, high - low)]


runs = pd.DataFrame(
    [
        {
            "network": one["kind"],
            "start": one["start"],
            "steps to 95%": sooner(one["right"]),
            "right at the end": one["right"][-1],
            "middle moves": moved(one["given"])[0],
            "spread moves": moved(one["given"])[1],
        }
        for one in followed
    ]
)
on_average = runs.drop(columns="start").groupby("network", sort=False).mean()
on_average.round(2).reset_index()
```

**Output**

| network | steps to 95% | right at the end | middle moves | spread moves |
| --- | --- | --- | --- | --- |
| plain | 2400 | 97.2 | 2.2 | 4.79 |
| normalized | 2440 | 97.59 | 1.16 | 4.02 |
| plain, a tenth of the rate | 1.212e+04 | 96.66 | 0.92 | 3.02 |
| normalized, a tenth | 6880 | 97.2 | 0.35 | 2.24 |
| plain, 5 times the rate | 2160 | 97.25 | 7.89 | 7.84 |
| normalized, 5 times | 1880 | 97.43 | 3.68 | 4.73 |
| plain, 30 times |  | 9.71 | 164.2 | 1.18 |
| normalized, 30 times | 5200 | 96.62 | 11.49 | 9.75 |
| normalized, its own best | 1920 | 97.54 | 3.06 | 5.14 |
| normalized, then disturbed | 2480 | 97.71 | 2.79 | 4.33 |

## The paper's figure 1, again

<sub>**kind** python</sub>

```python
# @name The paper's figure 1, again
import matplotlib.pyplot as plt


def draw_digits():
    plt.style.use("strata")
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), layout="constrained")
    steps = 200 * np.arange(1, 251)
    drawn = {
        "normalized": ("normalized", "C0", "-"),
        "plain": ("plain", "C1", "-"),
        "normalized, a tenth": ("normalized, a tenth of the rate", "C0", ":"),
        "plain, a tenth of the rate": ("plain, a tenth of the rate", "C1", ":"),
    }
    for kind, (name, color, line) in drawn.items():
        right = [one["right"] for one in followed if one["kind"] == kind]
        axes[0].plot(steps, np.mean(right, axis=0), line, color=color, label=name)
    axes[0].set(ylim=(85, 99), title="New digits right, %", xlabel="step")
    axes[0].legend(loc="lower right", fontsize=8)
    places = np.arange(251) * 200
    panels = ("plain", "normalized", "normalized, then disturbed")
    for ax, kind in zip(axes[1:], panels, strict=True):
        given = next(one["given"] for one in followed if one["kind"] == kind and one["start"] == 0)
        for which in range(3):
            ax.plot(places, given[:, which, 0], color="C1" if kind == "plain" else "C0", lw=1)
        ax.set(title=f"One sigmoid's inputs: {kind}", xlabel="step", ylim=(-9, 9))
        ax.title.set_fontsize(9)
    return fig


draw_digits()
```

![cell output](results/1.png)

## Learning rates and first weights

<sub>**kind** python</sub>

```python
# @name Learning rates and first weights
def draw_rates():
    plt.style.use("strata")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained", sharey=True)
    own = KINDS["plain"][2]
    for normed, color in ((False, "C1"), (True, "C0")):
        name = "normalized" if normed else "plain"
        of = "" if normed else " of the rate"
        kinds = (
            (f"{name}, a tenth{of}", 0.1),
            (name, 1),
            (f"{name}, 5 times" + ("" if normed else " the rate"), 5),
            (f"{name}, 30 times", 30),
        )
        ends = [on_average.loc[kind, "right at the end"] for kind, _ in kinds]
        rates = [times * own for _, times in kinds]
        axes[0].plot(rates, ends, "o-", color=color, label=name)
        widths = [width for width in WIDTHS if width != "fitted"]
        here = tried[(tried["normalized"] == normed) & (tried["rate"] == own)]
        ends = [here.loc[here["first weights"] == width, "right"].item() for width in widths]
        axes[1].plot(widths, ends, "o-", color=color, label=name)
    axes[0].set(xscale="log", xlabel="learning rate", ylabel="right, %", ylim=(89.5, 98.5))
    axes[0].set_title("After 50,000 steps (plain at the highest rate: 10%)")
    axes[1].set(xscale="log", xlabel="width of the first weights")
    axes[1].set_title("After 25,000 steps, one start")
    axes[0].legend(loc="lower left")
    return fig


draw_rates()
```

![cell output](results/2.png)

## Steady inputs, or something else?

<sub>**kind** python</sub>

```python
# @name Steady inputs, or something else?
# @timeout 3600
SLOW_RATE = 0.1 * KINDS["plain"][2]


def disturb(seed):
    """At the slow rate, where the normalized network is much the faster one: the same with noise
    put in right after the normalization. Gives when it is 95% right, how much is right at the
    end, and how far the middle of its sigmoids' inputs moves."""
    some = digits["choose"][0][:1000]
    net = start(seed, LAYERS, KINDS["plain"][1], True)
    right, middle = [], []
    for step, now in learn(net, seed, digits, 50000, SLOW_RATE, looks=250, noisy=True):
        key = jax.random.fold_in(jax.random.key(99), step)
        last = run(now, some, jax.nn.sigmoid, key=key, noisy=True)[1][-1]
        right.append(percent_right(now, digits, "test"))
        middle.append(np.median(last, axis=0))
    return sooner(right), right[-1], float(np.ptp(middle, axis=0).mean())


slow_noise = pd.DataFrame(
    side_by_side(disturb, [(seed,) for seed in STARTS]),
    columns=["steps to 95%", "right at the end", "middle moves"],
)
at_a_tenth = pd.DataFrame(
    [
        {"network, at a tenth of the rate": name} | dict(row)
        for name, row in (
            ("plain", on_average.loc["plain, a tenth of the rate", slow_noise.columns]),
            ("normalized", on_average.loc["normalized, a tenth", slow_noise.columns]),
            ("normalized, then disturbed", slow_noise.mean()),
        )
    ]
)
at_a_tenth.round(2)
```

**Output**

| network, at a tenth of the rate | steps to 95% | right at the end | middle moves |
| --- | --- | --- | --- |
| plain | 1.212e+04 | 96.66 | 0.92 |
| normalized | 6880 | 97.2 | 0.35 |
| normalized, then disturbed | 7320 | 97.29 | 1.87 |

## In place of dropout?

The paper says that a normalized network needs less to keep it from learning by heart. Here it
learns from 5,000 digits in place of 50,000, with and without **dropout**, which leaves out some of
the neurons at random at each step.

## Learning from 5,000 digits, with and without dropout

<sub>**kind** python</sub>

```python
# @name Learning from 5,000 digits, with and without dropout
# @timeout 3600
few_digits = digits | {"learn": tuple(part[:5000] for part in digits["learn"])}


def with_dropout(normed, drop, seed):
    size, rate = best[normed]["first weights"], best[normed]["rate"]
    net = start(seed, LAYERS, size, normed)
    *_, (_, net) = learn(net, seed, few_digits, 15000, rate, looks=1, drop=drop)
    return (
        normed,
        drop,
        seed,
        *(percent_right(net, few_digits, part) for part in ("learn", "choose", "test")),
    )


few = pd.DataFrame(
    side_by_side(
        with_dropout,
        [(n, drop, s) for n in (False, True) for drop in (0.0, 0.1, 0.2, 0.5) for s in range(3)],
    ),
    columns=["normalized", "dropout", "start", "right on its own", "held back", "new digits"],
)
few.drop(columns="start").groupby(["normalized", "dropout"]).mean().round(2).reset_index()
```

**Output**

| normalized | dropout | right on its own | held back | new digits |
| --- | --- | --- | --- | --- |
| False | 0 | 100 | 92.24 | 92.68 |
| False | 0.1 | 100 | 92.8 | 93.47 |
| False | 0.2 | 100 | 92.91 | 93.5 |
| False | 0.5 | 99.87 | 91.81 | 92.55 |
| True | 0 | 99.99 | 92.21 | 92.82 |
| True | 0.1 | 100 | 93.15 | 94 |
| True | 0.2 | 100 | 93.44 | 93.95 |
| True | 0.5 | 99.99 | 92.28 | 93.03 |

## Deeper, on photos

The paper's big test took the 1.2 million photos of ImageNet and many graphics cards. In its place,
a network of eight layers learns to tell ten kinds of small photos apart. Does it need far fewer
steps? And does it learn with sigmoids, which were thought not to work in deep networks?

## Eight layers that look at photos

<sub>**kind** python</sub>

```python
# @name Eight layers that look at photos
# @timeout 7200
WIDE = (3, 16, 16, 32, 32, 32, 64, 64, 64)
PHOTO_LAYERS = tuple((3, 3, a, b) for a, b in zip(WIDE, WIDE[1:], strict=False)) + ((64, 10),)
LONG, SHORT = 20000, 4000
BENDS = {"ReLU": jax.nn.relu, "sigmoid": jax.nn.sigmoid}


def see(name, normed, rate, steps=LONG, seed=0):
    """Learn from photos as the paper does, 32 at a time, with a push from the last move and a
    rate that fades away. Gives how many photos held back, and new ones, it gets right."""
    bend = BENDS[name]
    net = start(seed, PHOTO_LAYERS, "fitted", normed)
    seen = []
    for _, now in learn(
        net, seed, photos, steps, rate, bend, batch=32, looks=40, push=0.9, fade=0.01
    ):
        seen.append(percent_right(now, photos, "choose", bend))
    return {
        "bend": name,
        "normalized": normed,
        "rate": rate,
        "steps": steps,
        "start": seed,
        "held back": np.array(seen),
        "right": percent_right(now, photos, "test", bend),
    }


PLAIN_RATES = (0.003, 0.01, 0.03, 0.1)
plain_sight = side_by_side(see, [("ReLU", False, rate) for rate in PLAIN_RATES])
plain_rate = max(plain_sight, key=lambda one: one["held back"][-1])["rate"]
shown = plain_sight + side_by_side(
    see,
    [("ReLU", True, times * plain_rate) for times in (1, 5, 30)]
    + [("ReLU", True, times * plain_rate, SHORT) for times in (1, 5, 30)]
    + [("sigmoid", False, rate) for rate in (0.01, 0.1, 1.0)]
    + [("sigmoid", True, times * plain_rate) for times in (5, 30)],
)
pd.DataFrame(
    [{k: v for k, v in one.items() if k not in ("held back", "start")} for one in shown]
).round(2)
```

**Output**

| bend | normalized | rate | steps | right |
| --- | --- | --- | --- | --- |
| ReLU | False | 0 | 20000 | 56.14 |
| ReLU | False | 0.01 | 20000 | 66.5 |
| ReLU | False | 0.03 | 20000 | 70.01 |
| ReLU | False | 0.1 | 20000 | 58.97 |
| ReLU | True | 0.03 | 20000 | 76.06 |
| ReLU | True | 0.15 | 20000 | 75.92 |
| ReLU | True | 0.9 | 20000 | 68.16 |
| ReLU | True | 0.03 | 4000 | 64.95 |
| ReLU | True | 0.15 | 4000 | 62.72 |
| ReLU | True | 0.9 | 4000 | 48 |
| sigmoid | False | 0.01 | 20000 | 10 |
| sigmoid | False | 0.1 | 20000 | 10 |
| sigmoid | False | 1 | 20000 | 10 |
| sigmoid | True | 0.15 | 20000 | 68.51 |
| sigmoid | True | 0.9 | 20000 | 66.71 |

## Photos, step by step

<sub>**kind** python</sub>

```python
# @name Photos, step by step
def draw_photos():
    plt.style.use("strata")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained", sharey=True)
    lines = ("-", "--", ":", "-.")
    for ax, bend in zip(axes, BENDS, strict=True):
        for normed, color in ((True, "C0"), (False, "C1")):
            runs_here = [
                one
                for one in shown
                if (one["bend"], one["normalized"], one["steps"]) == (bend, normed, LONG)
            ]
            runs_here.sort(key=lambda one: -one["held back"][-1])
            for one, line in zip(runs_here, lines, strict=False):
                name = f"{'normalized' if normed else 'plain'}, rate {one['rate']:g}"
                steps = LONG / 40 * np.arange(1, 41)
                ax.plot(steps, one["held back"], line, color=color, lw=1.5, label=name)
        ax.set(title=f"With {bend}", xlabel="step")
        ax.legend(loc="lower right" if bend == "ReLU" else "center right", fontsize=8)
    axes[0].set_ylabel("photos held back, right, %")
    return fig


draw_photos()
```

![cell output](results/3.png)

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


def column(kind, name):
    return runs[runs["network"] == kind].set_index("start")[name]


def gap(kind, other, name="right at the end"):
    """How far one kind is above another from the same starts, and the standard error of that."""
    away = column(kind, name) - column(other, name)
    return away.mean(), away.std() / len(away) ** 0.5


def ends(kind):
    return on_average.loc[kind, "right at the end"]


def widths(normed):
    """The best and the worst end over how wide the first weights are, at the plain one's rate."""
    here = tried[(tried["normalized"] == normed) & (tried["rate"] == KINDS["plain"][2])]
    here = here[here["first weights"] != "fitted"]["right"]
    return here.max(), here.min()


higher = gap("normalized", "plain")
steadier = {
    name: column("normalized", name) / column("plain", name)
    for name in ("middle moves", "spread moves")
}
fast = [on_average.loc[kind, "steps to 95%"] for kind in ("normalized", "plain")]
claims = pd.DataFrame(
    [
        (
            "The normalized network learns faster and ends up more accurate",
            f"95% right after {fast[0]:,.0f} steps, plain {fast[1]:,.0f}; at the end "
            f"{ends('normalized'):.2f} and {ends('plain'):.2f}% right, {higher[0]:+.2f} points "
            f"(standard error {higher[1]:.2f})",
            word(
                [
                    (column("normalized", "steps to 95%") < column("plain", "steps to 95%")).all(),
                    higher[0] > 2 * higher[1],
                ]
            ),
        ),
        (
            "The inputs of its sigmoids stay much steadier, at least twice as steady",
            "their middle moves "
            f"{on_average.loc['normalized', 'middle moves']:.1f}, plain "
            f"{on_average.loc['plain', 'middle moves']:.1f}; their spread changes by "
            f"{on_average.loc['normalized', 'spread moves']:.1f}, plain "
            f"{on_average.loc['plain', 'spread moves']:.1f}",
            word((ratio <= 0.5).all() for ratio in steadier.values()),
        ),
        (
            "It can take much higher learning rates",
            f"at 5 and 30 times the rate {ends('normalized, 5 times'):.2f} and "
            f"{ends('normalized, 30 times'):.2f}% right, plain "
            f"{ends('plain, 5 times the rate'):.2f} and {ends('plain, 30 times'):.2f}%",
            word(
                [
                    ends("normalized, 5 times") >= ends("normalized") - 0.2,
                    ends("normalized, 30 times") >= ends("normalized") - 0.2,
                    ends("plain, 30 times") < ends("plain") - 1,
                ]
            ),
        ),
        (
            "It needs less care with the first weights",
            "first weights a thousand times as wide or as narrow: "
            f"{widths(True)[1]:.1f} to {widths(True)[0]:.1f}% right, plain {widths(False)[1]:.1f} "
            f"to {widths(False)[0]:.1f}%",
            word(
                [
                    widths(True)[0] - widths(True)[1] <= 0.5,
                    widths(False)[0] - widths(False)[1] > widths(True)[0] - widths(True)[1],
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
| The normalized network learns faster and ends up more accurate | 95% right after 2,440 steps, plain 2,400; at the end 97.59 and 97.20% right, +0.40 points (standard error 0.11) | in part |
| The inputs of its sigmoids stay much steadier, at least twice as steady | their middle moves 1.2, plain 2.2; their spread changes by 4.0, plain 4.8 | does not hold |
| It can take much higher learning rates | at 5 and 30 times the rate 97.43 and 96.62% right, plain 97.25 and 9.71% | in part |
| It needs less care with the first weights | first weights a thousand times as wide or as narrow: 95.8 to 97.2% right, plain 93.1 to 97.0% | in part |

## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. Three things were
settled later. None of them makes a verdict better for the paper:

- A tenth of the plain network's best rate was added when the first results were in, as the curves
  in the paper's figure 1 look like a slow rate. Of the verdicts only one uses it, whether steady
  inputs are why it is faster, since at the best rate it is not.
- The paper's network for photos has 13.6 million weights and learned from 1.2 million photos. Ours
  has eight layers and 50,000 small photos, so its results are listed beyond the paper's setup.
- Dropout is tried at 10, 20 and 50%, and the best on digits held back is the one that counts.

A cell that says *not tested* is one where there was nothing simple to add. Six networks together,
with the record on ImageNet, are out of reach here.

## The main claims, tested

<sub>**kind** python</sub>

```python
# @name The main claims, tested
def seen(bend, normed, times=None, steps=LONG):
    """The runs on photos with this bend, normalized or not, at so many times the plain rate."""
    return [
        one
        for one in shown
        if (one["bend"], one["normalized"], one["steps"]) == (bend, normed, steps)
        and (times is None or np.isclose(one["rate"], times * plain_rate))
    ]


def best_of(some):
    return max(some, key=lambda one: one["held back"][-1])


def reaches(one, mark):
    """The first step at which a run gets so many of the photos held back right."""
    there = np.flatnonzero(one["held back"] >= mark)
    return one["steps"] / 40 * (there[0] + 1) if len(there) else np.inf


plain_photos = best_of(seen("ReLU", False))
mark = plain_photos["held back"].max()
same_rate = reaches(seen("ReLU", True, 1)[0], mark)
in_a_hurry = [reaches(one, mark) for t in (5, 30) for one in seen("ReLU", True, t, SHORT)]
in_a_hurry += [reaches(one, mark) for t in (5, 30) for one in seen("ReLU", True, t)]
best_photos = best_of(seen("ReLU", True))
bent, bent_plain = best_of(seen("sigmoid", True)), best_of(seen("sigmoid", False))
own_gap = gap("normalized, its own best", "plain")
slow_plain, calm, shaken = (row for _, row in at_a_tenth.iterrows())
helped = few.groupby(["normalized", "dropout"])[["held back", "new digits"]].mean()
with_drop = {
    n: helped.loc[n].drop(index=0.0).sort_values("held back")["new digits"].iloc[-1]
    for n in (False, True)
}
alone = helped.loc[(True, 0.0), "new digits"]
NOTHING = ("", "not tested")


def own(number):
    return claims["here"][number], claims["verdict"][number]


def about(steps):
    return f"{steps:,.0f}" if np.isfinite(steps) else "never"


MAIN = [
    (
        claims["the paper says"][0],
        "abstract; section 4.1; figure 1a",
        own(0),
        (
            f"with the best rate and first weights for each {ends('normalized, its own best'):.2f} "
            f"and {ends('plain'):.2f}%, {own_gap[0]:+.2f} points (standard error {own_gap[1]:.2f})",
            word([own_gap[0] > 2 * own_gap[1]]),
        ),
    ),
    (
        "The inputs of its sigmoids stay much steadier, and that is why it learns faster",
        "sections 2 and 4.1; figure 1b, c",
        own(1),
        (
            f"at a tenth of the rate it is faster, 95% after {calm['steps to 95%']:,.0f} steps, plain "
            f"{slow_plain['steps to 95%']:,.0f}; with noise put back in, its middle moves "
            f"{shaken['middle moves']:.1f}, plain {slow_plain['middle moves']:.1f}, and it takes "
            f"{shaken['steps to 95%']:,.0f}",
            word([shaken["steps to 95%"] > slow_plain["steps to 95%"]]),
        ),
    ),
    (claims["the paper says"][2], "abstract; section 3.3", own(2), NOTHING),
    (claims["the paper says"][3], "abstract; section 3.3", own(3), NOTHING),
    (
        "Deep networks learn with sigmoids, which they do not without it",
        "abstract; section 4.2.2",
        NOTHING,
        (
            f"small photos: {bent['right']:.0f}% right, plain {bent_plain['right']:.0f}%, and plain "
            f"with ReLU {plain_photos['right']:.0f}%",
            word(
                [
                    all(one["right"] < 15 for one in seen("sigmoid", False)),
                    bent["right"] >= plain_photos["right"] - 10,
                ]
            ),
        ),
    ),
    (
        "On ImageNet it gets as far in 14 times fewer steps, and then further",
        "abstract; section 4.2; figures 2 and 3",
        NOTHING,
        (
            f"small photos: as good as the plain one ever gets, {mark:.1f}%, after "
            f"{about(same_rate)} steps at the same rate and {about(min(in_a_hurry))} at a higher "
            f"one, plain {about(reaches(plain_photos, mark))}; at the end {best_photos['right']:.1f}"
            f" and {plain_photos['right']:.1f}%",
            word(
                [
                    same_rate < reaches(plain_photos, mark) / 2,
                    min(in_a_hurry) <= reaches(plain_photos, mark) / 5,
                    best_photos["right"] > plain_photos["right"] + 1,
                ]
            ),
        ),
    ),
    (
        "It regularizes, so that dropout can go",
        "abstract; sections 3.4 and 4.2.1",
        NOTHING,
        (
            f"learning from 5,000 digits: {alone:.2f}% right without dropout and "
            f"{with_drop[True]:.2f} with it, plain with dropout {with_drop[False]:.2f}%",
            word([alone >= with_drop[False], alone >= with_drop[True] - 0.1]),
        ),
    ),
    ("Six such networks set a record on ImageNet", "section 4.2.3; figure 4", NOTHING, NOTHING),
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
| The normalized network learns faster and ends up more accurate | abstract; section 4.1; figure 1a | 95% right after 2,440 steps, plain 2,400; at the end 97.59 and 97.20% right, +0.40 points (standard error 0.11) | in part | with the best rate and first weights for each 97.54 and 97.20%, +0.35 points (standard error 0.07) | holds |
| The inputs of its sigmoids stay much steadier, and that is why it learns faster | sections 2 and 4.1; figure 1b, c | their middle moves 1.2, plain 2.2; their spread changes by 4.0, plain 4.8 | does not hold | at a tenth of the rate it is faster, 95% after 6,880 steps, plain 12,120; with noise put back in, its middle moves 1.9, plain 0.9, and it takes 7,320 | does not hold |
| It can take much higher learning rates | abstract; section 3.3 | at 5 and 30 times the rate 97.43 and 96.62% right, plain 97.25 and 9.71% | in part |  | not tested |
| It needs less care with the first weights | abstract; section 3.3 | first weights a thousand times as wide or as narrow: 95.8 to 97.2% right, plain 93.1 to 97.0% | in part |  | not tested |
| Deep networks learn with sigmoids, which they do not without it | abstract; section 4.2.2 |  | not tested | small photos: 69% right, plain 10%, and plain with ReLU 70% | holds |
| On ImageNet it gets as far in 14 times fewer steps, and then further | abstract; section 4.2; figures 2 and 3 |  | not tested | small photos: as good as the plain one ever gets, 69.8%, after 5,500 steps at the same rate and 6,000 at a higher one, plain 18,500; at the end 76.1 and 70.0% | in part |
| It regularizes, so that dropout can go | abstract; sections 3.4 and 4.2.1 |  | not tested | learning from 5,000 digits: 92.82% right without dropout and 93.95 with it, plain with dropout 93.50% | does not hold |
| Six such networks set a record on ImageNet | section 4.2.3; figure 4 |  | not tested |  | not tested |

```text title="stderr"
Arrow serialization of 'calm' (Series) failed (("Expected bytes, got a 'float' object", 'Conversion failed for column 1 with type object')); falling back to JSON-tagged-arrow. Direct-Arrow consumers (DuckDB/Polars) won't be able to read this artifact.
Arrow serialization of 'shaken' (Series) failed (("Expected bytes, got a 'float' object", 'Conversion failed for column 2 with type object')); falling back to JSON-tagged-arrow. Direct-Arrow consumers (DuckDB/Polars) won't be able to read this artifact.
Arrow serialization of 'slow_plain' (Series) failed (("Expected bytes, got a 'float' object", 'Conversion failed for column 0 with type object')); falling back to JSON-tagged-arrow. Direct-Arrow consumers (DuckDB/Polars) won't be able to read this artifact.
```

## Use it

- **Use it where networks are deep or rates are high.** In a small network whose rate has been
  chosen with care, it buys little.
- **It forgives a poor choice of rate and of first weights.** That is worth a lot when there is no
  time to try them all.
- **Mind the switch.** A normalized network works one way while it learns and another when it is
  used. Forgetting to switch is the most common mistake with it.
- **Do not explain it by steady inputs.** See Santurkar and others, *How Does Batch Normalization
  Help Optimization?*, NeurIPS 2018.
- **Cite the paper** for the method: Ioffe and Szegedy, *Batch Normalization: Accelerating Deep
  Network Training by Reducing Internal Covariate Shift*, ICML 2015. Cite this notebook for the
  check.

*Data: [MNIST](https://ossci-datasets.s3.amazonaws.com/mnist/) of LeCun, Cortes and Burges, and
[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) of Krizhevsky, Nair and Hinton.*
