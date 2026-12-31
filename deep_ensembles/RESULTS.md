# Deep Ensembles, rebuilt

Balaji Lakshminarayanan, Alexander Pritzel and Charles Blundell, NeurIPS 2017
([paper](https://arxiv.org/abs/1612.01474)).

A neural network gives an answer, and seems just as sure when it has never seen anything like the
question. How can it tell us that it does not know? In 2017 the best known way was to run one
network many times, each time with some of its numbers left out. *Simple and Scalable Predictive
Uncertainty Estimation using Deep Ensembles* had a plainer idea: teach the same network five times,
each from its own random start, and see where the five disagree.

This notebook does that with numbers and with pictures, next to that rival, and then asks what the
paper did not: is it the five networks, or only that there are five times as many weights?

**What came out**

- On eight tables of numbers, five networks are clearly less surprised by new rows than dropout on
  seven. On the smallest, with 308 yachts, they are clearly worse. The paper had them ahead there.
- Teaching a network to say how wide a spread to expect helps on five of the eight tables. On three
  of those the networks that never learned it are often sure and far off. On the two smallest tables
  they do better without it.
- On handwritten digits, ten networks make 1.36% mistakes where one makes 1.94%, and are far less
  often surely wrong. Most of the gain is there with five.
- With as many passes, dropout is worse on every measure of that kind, with either share of the
  numbers left out.
- Shown letters in place of digits, one network is right on only 61% of the pictures of which it
  says it is sure. With ten it is 79%. Dropout that leaves out half of the numbers does better at
  that, 84%, but makes about twice as many mistakes on the digits themselves.
- It is not the number of weights *(not in the paper)*. One network with as many weights as the five
  is no better than a small one on digits, and barely better on clothes. Telling a network to be
  less sure, by one number, closes about a third of the gap in surprise on digits and half of it on
  clothes. It mends no mistakes.

Not tested: street numbers and ImageNet, which need far more computing.

Press **Run All**. The first run downloads 60 MB. The rest takes about 40 minutes on four cores.

## Foretell a number, and say how sure you are

A network that gives one number says nothing of how far off it may be. Here it gives two: the
number, and how wide a spread to expect around it. It is taught by the *log score*, which is low
only if the truth is likely under what it says. Being surely wrong costs a great deal.

Then five such networks learn from the same rows, each from its own random start. Where they agree,
the mix of the five is narrow. Where they do not, it is wide. That is a **deep ensemble**, and it is
all the paper does.

Its rival is **dropout** (Gal and Ghahramani, [2016](https://arxiv.org/abs/1506.02142)). One network
answers many times, each time with some of its numbers left out at random. How much its answers
differ says how unsure it is.

## Eight tables with a number to foretell

<sub>**kind** python</sub>

```python
# @name Eight tables with a number to foretell
# @fetch concrete_file https://raw.githubusercontent.com/yaringal/DropoutUncertaintyExps/master/UCI_Datasets/concrete/data/data.txt
# @fetch energy_file https://raw.githubusercontent.com/yaringal/DropoutUncertaintyExps/master/UCI_Datasets/energy/data/data.txt
# @fetch arm_file https://raw.githubusercontent.com/yaringal/DropoutUncertaintyExps/master/UCI_Datasets/kin8nm/data/data.txt
# @fetch ship_file https://raw.githubusercontent.com/yaringal/DropoutUncertaintyExps/master/UCI_Datasets/naval-propulsion-plant/data/data.txt
# @fetch power_file https://raw.githubusercontent.com/yaringal/DropoutUncertaintyExps/master/UCI_Datasets/power-plant/data/data.txt
# @fetch protein_file https://raw.githubusercontent.com/yaringal/DropoutUncertaintyExps/master/UCI_Datasets/protein-tertiary-structure/data/data.txt
# @fetch wine_file https://raw.githubusercontent.com/yaringal/DropoutUncertaintyExps/master/UCI_Datasets/wine-quality-red/data/data.txt
# @fetch yacht_file https://raw.githubusercontent.com/yaringal/DropoutUncertaintyExps/master/UCI_Datasets/yacht/data/data.txt
import numpy as np
import pandas as pd


def table(file, answer=-1, columns=None):
    """Its columns, without those that never change, and the number to foretell."""
    rows = np.loadtxt(file)
    answers = rows[:, answer]
    x = np.delete(rows, answer, axis=1)[:, :columns]
    return x[:, x.std(axis=0) > 0], answers


# The ship has a second answer in its last column, which is left out.
TABLES = {
    "concrete": table(concrete_file),
    "energy": table(energy_file),
    "robot arm": table(arm_file),
    "ship": table(ship_file, 16, 16),
    "power plant": table(power_file),
    "protein": table(protein_file),
    "red wine": table(wine_file),
    "yacht": table(yacht_file),
}
pd.DataFrame([{"table": n, "rows": len(x), "columns": x.shape[1]} for n, (x, _) in TABLES.items()])
```

**Output**

| table | rows | columns |
| --- | --- | --- |
| concrete | 1030 | 8 |
| energy | 768 | 8 |
| robot arm | 8192 | 8 |
| ship | 11934 | 15 |
| power plant | 9568 | 4 |
| protein | 45730 | 9 |
| red wine | 1599 | 11 |
| yacht | 308 | 6 |

### On a curve

The paper's first example: twenty points on $y = x^3$ with noise. The networks see only the middle.
What do they say of the ends?

## Networks that also say how sure they are

<sub>**kind** python</sub>

```python
# @name Networks that also say how sure they are

import jax
import jax.numpy as jnp


def start(key, sizes):
    """Weights of a small network, drawn as He and others do."""
    keys = jax.random.split(key, len(sizes) - 1)
    pairs = zip(keys, sizes[:-1], sizes[1:], strict=True)
    return [(jax.random.normal(k, (i, o)) * jnp.sqrt(2 / i), jnp.zeros(o)) for k, i, o in pairs]


def run(net, x, key=None, rate=0.0):
    """The network's answer. With a key, each number that goes into a layer is dropped at `rate`."""
    for n, (weights, bias) in enumerate(net):
        if key is not None:
            kept = jax.random.bernoulli(jax.random.fold_in(key, n), 1 - rate, x.shape)
            x = jnp.where(kept, x / (1 - rate), 0)
        x = x @ weights + bias
        if n < len(net) - 1:
            x = jax.nn.relu(x)
    return x


def spread(raw):
    """What a network says of a number: the middle, and the variance around it."""
    return raw[..., 0], jax.nn.softplus(raw[..., 1]) + 1e-6


def surprise(middle, variance, y):
    """Minus the log likelihood of y: low is good."""
    return 0.5 * (jnp.log(2 * jnp.pi * variance) + (y - middle) ** 2 / variance)


def adam(loss, net, key, x, y, steps, batch, rate):
    """Learn with Adam from batches drawn at random, all in one loop that JAX compiles."""
    still = jax.tree.map(jnp.zeros_like, net)

    def step(state, n):
        net, first, second = state
        drawn, more = jax.random.split(jax.random.fold_in(key, n))
        some = jax.random.randint(drawn, (batch,), 0, len(x))
        slope = jax.grad(loss)(net, x[some], y[some], more)
        first = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, first, slope)
        second = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g**2, second, slope)
        t = n + 1.0
        net = jax.tree.map(
            lambda w, m, v: w - rate * (m / (1 - 0.9**t)) / (jnp.sqrt(v / (1 - 0.999**t)) + 1e-8),
            net,
            first,
            second,
        )
        return (net, first, second), None

    return jax.lax.scan(step, (net, still, still), jnp.arange(steps))[0][0]
```

## Five networks, or one that drops numbers

<sub>**kind** python</sub>

```python
# @name Five networks, or one that drops numbers
# @timeout 7200
from functools import partial

RATES = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
DROPS = (0.005, 0.01, 0.05, 0.1)
NOISES = np.geomspace(0.003, 1, 40)  # the variance around an answer, for the dropout network


def loss(kind, drop, net, x, y, key):
    """What a network is taught by: the log score of what it says, or the squares of its misses."""
    middle, variance = spread(run(net, x, key, drop) if kind == "dropout" else run(net, x))
    return jnp.mean(surprise(middle, variance, y) if kind == "log score" else (y - middle) ** 2)


def splits(name, how_many, held=0.1, within=None):
    """Random splits, each on the scale of the rows to learn from. `within` splits those again, to
    choose settings without a look at the new rows."""
    x, y = TABLES[name]
    out = []
    for seed in range(how_many):
        order = np.random.default_rng(seed).permutation(len(x))
        known, new = np.split(order, [round((1 - held) * len(x))])
        if within:
            known, new = np.split(known, [round((1 - within) * len(known))])
        low, wide = x[known].mean(axis=0), x[known].std(axis=0)
        wide = np.where(wide > 0, wide, 1)
        mean, scale = y[known].mean(), y[known].std()
        one = [(x[known] - low) / wide, (y[known] - mean) / scale]
        out.append([*one, (x[new] - low) / wide, (y[new] - mean) / scale, scale])
    return [jnp.array(np.stack(part), jnp.float32) for part in zip(*out, strict=True)]


def learn(name, kind, x, y, rates, drops=(0.0,), nets=1, epochs=40):
    """Networks for each split, rate, share dropped and start, all learning side by side."""
    size = 100 if name == "protein" else 50
    steps = epochs * -(-x.shape[1] // 100)

    def one(x, y, rate, drop, key):
        net = start(key, (x.shape[1], size, 2))
        return adam(partial(loss, kind, drop), net, key, x, y, steps, 100, rate)

    many = one
    for axis in (
        (None,) * 4 + (0,),
        (None,) * 3 + (0, 0),
        (None, None, 0, None, 0),
        (0, 0) + (None,) * 2 + (0,),
    ):
        many = jax.vmap(many, axis)
    keys = jax.random.split(jax.random.key(0), (len(x), len(rates), len(drops), nets))
    return jax.jit(many)(x, y, jnp.array(rates), jnp.array(drops), keys)


def together(nets, kind, x):
    """What several networks say as one: the middle and the variance of the even mix of them."""
    middle, variance = spread(jax.vmap(run, (0, None))(nets, x))
    if kind == "squares":
        variance = jnp.full_like(middle, 1e-6)
    return middle.mean(axis=0), variance.mean(axis=0) + middle.var(axis=0)


def dropping(net, drop, x, y, passes=1000):
    """Many answers of one network, each with other numbers dropped. Gives their middle, and the
    surprise of y for each of the NOISES."""

    def add(sums, key):
        said = run(net, x, key, drop)[:, 0]
        far = -0.5 * (y - said) ** 2 / NOISES[:, None]
        return (sums[0] + said / passes, jnp.logaddexp(sums[1], far)), None

    keys = jax.random.split(jax.random.key(1), passes)
    (middle, total), _ = jax.lax.scan(add, (0 * y, jnp.full((len(NOISES), len(y)), -jnp.inf)), keys)
    noise = 0.5 * jnp.log(2 * jnp.pi * NOISES)
    return middle, (noise - (total.T - jnp.log(passes))).mean(axis=0)
```

## Twenty points on a curve

<sub>**kind** python</sub>

```python
# @name Twenty points on a curve
import matplotlib.pyplot as plt


def draw_toy(seed=0):
    """Learn a curve from 20 points between -4 and 4, and ask about -6 to 6."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-4, 4, 20)
    y = x**3 + rng.normal(0, 3, 20)
    size, scale = x.std(), y.std()
    known = jnp.array(x[None, :, None] / size), jnp.array((y[None] - y.mean()) / scale)
    ask = np.linspace(-6, 6, 200)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True, layout="constrained")
    shown = (("squares", 5, "Five, on squares"), ("log score", 1, "One, on the log score"))
    shown += (("log score", 5, "Five, on the log score"),)
    for ax, (kind, count, title) in zip(axes, shown, strict=True):
        nets = learn("toy", kind, *known, (0.01,), nets=count, epochs=1000)
        nets = jax.tree.map(lambda w: w[0, 0, 0], nets)
        middle, variance = together(nets, kind, jnp.array(ask[:, None] / size))
        middle, sure = np.asarray(middle) * scale + y.mean(), np.sqrt(variance) * scale
        ax.fill_between(ask, middle - 3 * sure, middle + 3 * sure, alpha=0.25, lw=0)
        ax.plot(ask, middle, label="what they say, give or take three spreads")
        ax.plot(ask, ask**3, color="0.4", ls=":", label="the curve")
        ax.plot(x, y, ".", color="0.2", label="the points")
        ax.set_title(title)
        ax.set_ylim(-250, 250)
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, fontsize=9
    )
    return fig


plt.style.use("strata")
draw_toy()
```

![cell output](results/1.png)

### On eight tables

The tables, the size of the networks, the 40 rounds of learning and the 20 random splits are as in
the paper, which took them from earlier work. Each way first chooses how fast to learn, on rows held
back from the ones to learn from. Dropout also chooses how much to leave out and how much noise to
expect.

*Surprise* is minus the log likelihood of a new row. Low is good, and it can be below zero.

## A learning rate for each table and each way

<sub>**kind** python</sub>

```python
# @name A learning rate for each table and each way
# @timeout 7200
KINDS = ("log score", "squares", "dropout")


def surprises(nets, kind, x, y, scale, drops=None, passes=1000):
    """For each split and setting: the surprise of the new rows, and the size of the misses. For
    dropout there is one for each of the NOISES."""
    if kind == "dropout":

        def judge(net, drop, x, y):
            middle, surprised = dropping(jax.tree.map(lambda w: w[0], net), drop, x, y, passes)
            return surprised, jnp.mean((y - middle) ** 2)

        over_drops = jax.vmap(judge, (0, 0, None, None))
        over_rates = jax.vmap(over_drops, (0, None, None, None))
        every = jax.jit(jax.vmap(over_rates, (0, None, 0, 0)))
        surprised, missed = every(nets, jnp.array(drops), x, y)
    else:

        def judge(nets, x, y):
            middle, variance = together(nets, kind, x)
            return surprise(middle, variance, y).mean(), jnp.mean((y - middle) ** 2)

        over_drops = jax.vmap(judge, (0, None, None))
        every = jax.jit(jax.vmap(jax.vmap(over_drops, (0, None, None)), (0, 0, 0)))
        surprised, missed = every(nets, x, y)
    surprised, missed = np.asarray(surprised, float), np.asarray(missed, float)
    size = (len(x),) + (1,) * (surprised.ndim - 1)
    # Back on the scale of the table itself.
    return surprised + np.log(np.asarray(scale)).reshape(size), np.sqrt(missed) * np.asarray(
        scale
    ).reshape((len(x),) + (1,) * (missed.ndim - 1))


def choose(name, kind, how_many=3):
    """The setting with the lowest surprise on a fifth of the rows to learn from, held back."""
    x, y, held, its_y, scale = splits(name, how_many, within=0.2)
    drops = DROPS if kind == "dropout" else (0.0,)
    nets = learn(name, kind, x, y, RATES, drops, nets=1 if kind == "dropout" else 5)
    found = surprises(nets, kind, held, its_y, scale, drops, passes=200)[0].mean(axis=0)
    found = np.where(np.isfinite(found), found, np.inf)
    at = np.unravel_index(found.argmin(), found.shape)
    best = {"rate": RATES[at[0]], "drop": drops[at[1]]}
    return best | ({"noise": int(at[2])} if kind == "dropout" else {})


chosen = {(name, kind): choose(name, kind) for name in TABLES for kind in KINDS}
pd.DataFrame([{"table": n, "taught by": k} | best for (n, k), best in chosen.items()])
```

**Output**

| table | taught by | rate | drop | noise |
| --- | --- | --- | --- | --- |
| concrete | log score | 0.01 | 0 |  |
| concrete | squares | 1 | 0 |  |
| concrete | dropout | 0.03 | 0.005 | 25 |
| energy | log score | 0.01 | 0 |  |
| energy | squares | 0.1 | 0 |  |
| energy | dropout | 0.03 | 0.005 | 13 |
| robot arm | log score | 0.01 | 0 |  |
| robot arm | squares | 0.03 | 0 |  |
| robot arm | dropout | 0.01 | 0.005 | 23 |
| ship | log score | 0.003 | 0 |  |
| ship | squares | 0.03 | 0 |  |
| ship | dropout | 0.03 | 0.005 | 16 |
| power plant | log score | 0.01 | 0 |  |
| power plant | squares | 1 | 0 |  |
| power plant | dropout | 0.01 | 0.005 | 19 |
| protein | log score | 0.003 | 0 |  |
| protein | squares | 0.3 | 0 |  |
| protein | dropout | 0.003 | 0.005 | 34 |
| red wine | log score | 0.01 | 0 |  |
| red wine | squares | 0.1 | 0 |  |

*…showing 20 of 24 rows*

## How surprised are they by new rows?

<sub>**kind** python</sub>

```python
# @name How surprised are they by new rows?
# @timeout 7200
def results(name):
    """Each way on 20 splits of the rows, 5 for the large protein table, as in the paper."""
    x, y, new_x, new_y, scale = splits(name, 5 if name == "protein" else 20)
    out = []
    for kind in KINDS:
        best, count = chosen[name, kind], 1 if kind == "dropout" else 5
        drops = (best["drop"],)
        nets = learn(name, kind, x, y, (best["rate"],), drops, count)
        said = surprises(nets, kind, new_x, new_y, scale, drops)
        surprised = said[0][:, 0, 0, best["noise"]] if kind == "dropout" else said[0][:, 0, 0]
        out.append((kind, surprised, said[1][:, 0, 0]))
        if kind == "log score":
            first = jax.tree.map(lambda w: w[:, :, :, :1], nets)
            alone = surprises(first, kind, new_x, new_y, scale)
            out.append(("one network", alone[0][:, 0, 0], alone[1][:, 0, 0]))
    return [
        {"table": name, "way": way, "split": n, "surprise": s, "miss": m}
        for way, surprised, missed in out
        for n, (s, m) in enumerate(zip(surprised, missed, strict=True))
    ]


runs = pd.DataFrame([row for name in TABLES for row in results(name)])
# Minus log likelihood in the paper's table 1: MC dropout, then deep ensembles.
PAPER = {
    "concrete": (3.04, 3.06),
    "energy": (1.99, 1.38),
    "robot arm": (-0.95, -1.20),
    "ship": (-3.80, -5.63),
    "power plant": (2.80, 2.79),
    "protein": (2.89, 2.83),
    "red wine": (0.93, 0.94),
    "yacht": (1.55, 1.18),
}
surprised = runs.pivot_table(index="table", columns="way", values="surprise", sort=False)
missed = runs.pivot_table(index="table", columns="way", values="miss", sort=False)
paper = pd.DataFrame(PAPER, index=["dropout, paper", "five networks, paper"]).T
shown = surprised.rename(columns={"log score": "five networks", "squares": "five, on squares"})
pd.concat([shown, paper], axis=1).loc[list(TABLES)].rename_axis("table").reset_index().round(2)
```

**Output**

| table | five networks | one network | five, on squares | dropout | dropout, paper | five networks, paper |
| --- | --- | --- | --- | --- | --- | --- |
| concrete | 3.02 | 3.18 | 4.72 | 3.15 | 3.04 | 3.06 |
| energy | 1.7 | 1.83 | 1.5 | 1.94 | 1.99 | 1.38 |
| robot arm | -1.2 | -1.1 | 0.65 | -1.02 | -0.95 | -1.2 |
| ship | -5.41 | -5.39 | -5.24 | -4.34 | -3.8 | -5.63 |
| power plant | 2.79 | 2.83 | 9.86 | 2.81 | 2.8 | 2.79 |
| protein | 2.78 | 2.81 | 15.71 | 2.9 | 2.89 | 2.83 |
| red wine | 0.94 | 1.06 | 17 | 0.97 | 0.93 | 0.94 |
| yacht | 2.51 | 2.51 | 1.92 | 1.68 | 1.55 | 1.18 |

## Digits

Now the answer is one of ten digits. The networks have three layers of 200, as in the paper. Four
things are compared, all with 1, 5 and 10 networks or passes.

- **Networks** that differ only in their random start and in the order of the pictures.
- **Pushed pictures.** Each picture is learned from twice, the second time after a tiny step in the
  direction that hurts the network most.
- **Noise.** The same with a tiny step in a random direction.
- **Dropout**, with 0.1 or 0.5 of the numbers left out.

## Digits, letters and clothes

<sub>**kind** python</sub>

```python
# @name Digits, letters and clothes
# @fetch digits_train https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz
# @fetch digits_train_labels https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz
# @fetch digits_test https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz
# @fetch digits_test_labels https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz
# @fetch clothes_train https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/train-images-idx3-ubyte.gz
# @fetch clothes_train_labels https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/train-labels-idx1-ubyte.gz
# @fetch clothes_test https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/t10k-images-idx3-ubyte.gz
# @fetch clothes_test_labels https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/t10k-labels-idx1-ubyte.gz
# @fetch letters_test https://huggingface.co/datasets/tanganke/emnist_letters/resolve/4236c26fe034bc5b23851adc00067fa87b8ac16b/emnist-letters/test-00000-of-00001.parquet
import gzip
from io import BytesIO

import pyarrow.parquet as pq
from PIL import Image


def pictures(file):
    raw = gzip.decompress(file.read_bytes())
    return np.frombuffer(raw, np.uint8, offset=16).reshape(-1, 784).astype(np.float32) / 255


def labels(file):
    return np.frombuffer(gzip.decompress(file.read_bytes()), np.uint8, offset=8).astype(np.int32)


digits = pictures(digits_train), labels(digits_train_labels)
new_digits = pictures(digits_test), labels(digits_test_labels)
clothes = pictures(clothes_train), labels(clothes_train_labels)
new_clothes = pictures(clothes_test), labels(clothes_test_labels)
rows = pq.read_table(letters_test).to_pydict()["image"]
letters = np.stack([np.asarray(Image.open(BytesIO(row["bytes"]))).ravel() for row in rows])
letters = letters[np.random.default_rng(0).permutation(len(letters))[:10000]] / np.float32(255)
```

## Networks that sort pictures

<sub>**kind** python</sub>

```python
# @name Networks that sort pictures
from functools import partial

WIDE = (784, 200, 200, 200, 10)


def begin(key, sizes=WIDE):
    """Three layers of 200, each with its own scale and shift after the batch is made even."""
    return [(w, b, jnp.ones(len(b))) for w, b in start(key, sizes)]


def sort(net, x, even=None, key=None, drop=0.0):
    """Scores for the ten classes, and each layer's average and spread over the batch. `even` has
    those of the rows it learned from, to use in place of the batch's own."""
    seen = []
    for n, (weights, shift, scale) in enumerate(net):
        x = x @ weights
        if n < len(net) - 1:
            seen.append((x.mean(axis=0), x.var(axis=0)))
            middle, spreads = seen[-1] if even is None else even[n]
            x = jax.nn.relu(scale * (x - middle) / jnp.sqrt(spreads + 1e-5) + shift)
            if key is not None:
                kept = jax.random.bernoulli(jax.random.fold_in(key, n), 1 - drop, x.shape)
                x = jnp.where(kept, x / (1 - drop), 0)
        else:
            x = x + shift
    return x, seen


def sorting_loss(way, drop, net, x, y, key):
    """The log score. `pushed` adds each picture again after a small step in the direction that
    hurts most, and `noise` after one in a random direction."""

    def score(net, x):
        said = jax.nn.log_softmax(sort(net, x, key=key if drop else None, drop=drop)[0])
        return -said[jnp.arange(len(y)), y].mean()

    if way == "plain":
        return score(net, x)
    if way == "pushed":
        away = jnp.sign(jax.grad(score, 1)(net, x))
    else:
        away = jax.random.rademacher(jax.random.fold_in(key, 9), x.shape, x.dtype)
    return score(net, x) + score(net, x + PUSH * away)


PUSH = 0.01  # a hundredth of the range from black to white, as in the paper


@partial(jax.jit, static_argnames=("way", "drop", "epochs", "nets", "sizes"))
def teach(x, y, key, way="plain", drop=0.0, epochs=10, nets=5, sizes=WIDE):
    """Several networks side by side, each from its own start and its own order of pictures."""

    def one(key):
        net = begin(key, sizes)
        steps = epochs * (len(x) // 100)
        net = adam(partial(sorting_loss, way, drop), net, key, x, y, steps, 100, 0.001)
        # The averages and spreads of 10,000 pictures, for use on one new picture at a time. With
        # numbers left out if that is how it learned and answers, since they widen the spreads.
        return net, sort(net, x[:10000], key=key if drop else None, drop=drop)[1]

    return jax.vmap(one)(jax.random.split(key, nets))


@jax.jit
def chances(taught, x):
    """What each network says of each picture."""
    return jax.vmap(lambda one: jax.nn.softmax(sort(one[0], x, one[1])[0]))(taught)
```

## Teach them the digits

<sub>**kind** python</sub>

```python
# @name Teach them the digits
# @timeout 7200
MANY = (1, 5, 10)


def measures(chance, y):
    """Percent told wrong, the log score and the Brier score. Low is good for all three."""
    right = np.eye(10)[y]
    told = np.clip(chance[np.arange(len(y)), y], 1e-12, 1)
    return {
        "wrong": 100 * np.mean(chance.argmax(axis=1) != y),
        "surprise": -np.log(told).mean(),
        "Brier": ((chance - right) ** 2).mean(),
    }


def unsure(chance):
    """The entropy of what is said: 0 when sure of one class, 2.3 when all ten are even."""
    return -(chance * np.log(np.clip(chance, 1e-12, 1))).sum(axis=1)


def drops_by(taught, x, drop, passes, key):
    """One network's average answer over passes with other numbers dropped each time."""
    net, even = taught
    keys = jax.random.split(key, passes)
    said = jax.lax.map(lambda k: jax.nn.softmax(sort(net, x, even, k, drop)[0]), keys)
    return said.mean(axis=0)


def groups(x, y, asked, seed=0, epochs=10):
    """Average answers of 1, 5 and 10 networks, or passes, to each set of pictures in `asked`.
    Every group has its own networks."""
    out = []
    for n, (way, count) in enumerate({"plain": 20, "pushed": 10, "noise": 10}.items()):
        taught = teach(x, y, jax.random.key(seed + n), way, 0.0, epochs, count)
        said = [np.asarray(chances(taught, some)) for some in asked]
        for many in MANY:
            for first in range(0, count, many):
                some = [one[first : first + many].mean(axis=0) for one in said]
                out.append((way, many, first // many, some))
    for n, drop in enumerate((0.1, 0.5)):
        taught = teach(x, y, jax.random.key(seed + 10 + n), "plain", drop, epochs, 4)
        for repeat in range(4):
            one = jax.tree.map(lambda w, repeat=repeat: w[repeat], taught)
            for many in MANY:
                key = jax.random.key(100 * repeat + many)
                some = [np.asarray(drops_by(one, some, drop, many, key)) for some in asked]
                out.append((f"dropout {drop}", many, repeat, some))
    return out


on_digits = groups(*digits, (new_digits[0], letters, new_clothes[0]))
```

## How good are they, and how sure?

<sub>**kind** python</sub>

```python
# @name How good are they, and how sure?
def judged(answers, y):
    """One row for each group: how it does on the known kinds, and on a stranger."""
    rows = []
    for way, many, group, (known, stranger, *_) in answers:
        mixed = np.concatenate([known, stranger])
        right = np.concatenate([known.argmax(axis=1) == y, np.zeros(len(stranger), bool)])
        sure = mixed.max(axis=1) >= 0.9
        rows.append(
            {"way": way, "networks": many, "group": group}
            | measures(known, y)
            | {
                "unsure of known": unsure(known).mean(),
                "unsure of strangers": unsure(stranger).mean(),
                "right when sure": 100 * right[sure].mean(),
            }
        )
    return pd.DataFrame(rows)


digit_groups = judged(on_digits, new_digits[1])
digit_table = digit_groups.groupby(["way", "networks"], sort=False).mean().drop(columns="group")
digit_table.reset_index().round(4)
```

**Output**

| way | networks | wrong | surprise | Brier | unsure of known | unsure of strangers | right when sure |
| --- | --- | --- | --- | --- | --- | --- | --- |
| plain | 1 | 1.936 | 0.071 | 0.0031 | 0.0293 | 0.3654 | 61.28 |
| plain | 5 | 1.333 | 0.0428 | 0.0021 | 0.0484 | 0.7077 | 76.79 |
| plain | 10 | 1.365 | 0.0399 | 0.0019 | 0.0519 | 0.7673 | 79.04 |
| pushed | 1 | 1.533 | 0.0491 | 0.0023 | 0.0346 | 0.4861 | 65.62 |
| pushed | 5 | 1.2 | 0.0369 | 0.0018 | 0.0458 | 0.7169 | 75.65 |
| pushed | 10 | 1.21 | 0.0357 | 0.0017 | 0.0479 | 0.7581 | 77.18 |
| noise | 1 | 1.924 | 0.0703 | 0.0031 | 0.0292 | 0.3634 | 61.13 |
| noise | 5 | 1.33 | 0.0431 | 0.0021 | 0.0481 | 0.7004 | 76.18 |
| noise | 10 | 1.29 | 0.0403 | 0.0019 | 0.052 | 0.7688 | 78.61 |
| dropout 0.1 | 1 | 2.248 | 0.0783 | 0.0035 | 0.0428 | 0.43 | 63.21 |
| dropout 0.1 | 5 | 1.85 | 0.0608 | 0.0029 | 0.0558 | 0.5979 | 70.79 |
| dropout 0.1 | 10 | 1.8 | 0.058 | 0.0028 | 0.0582 | 0.622 | 71.88 |
| dropout 0.5 | 1 | 4.275 | 0.1492 | 0.0066 | 0.137 | 0.6388 | 67.68 |
| dropout 0.5 | 5 | 2.777 | 0.1086 | 0.0047 | 0.1907 | 0.9594 | 81.77 |
| dropout 0.5 | 10 | 2.583 | 0.104 | 0.0044 | 0.2003 | 1.013 | 83.7 |

### Strangers

A network that knows only digits is shown letters. Whatever it says is wrong, so it should not be
sure. *Unsure* is the entropy of its answer: 0 when it is sure of one digit, 2.3 when all ten are
even. *Right when sure* mixes 10,000 digits with 10,000 letters and looks only at the pictures of
which it is at least 90% sure.

## More networks, fewer mistakes

<sub>**kind** python</sub>

```python
# @name More networks, fewer mistakes
plt.style.use("strata")


def draw_sorted(rows):
    names = {
        "plain": "networks",
        "pushed": "networks, pushed pictures",
        "dropout 0.1": "dropout of a tenth",
    }
    asked = {
        "wrong": "told wrong, %",
        "surprise": "surprise",
        "unsure of strangers": "how unsure of letters",
    }
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    for ax, (measure, label) in zip(axes, asked.items(), strict=True):
        for way, name in names.items():
            some = rows[rows["way"] == way].groupby("networks")[measure].mean()
            ax.plot(some.index, some, marker="o", label=name)
        ax.set_xlabel("networks, or passes")
        ax.set_xticks(MANY)
        ax.set_title(label)
    axes[0].legend(fontsize=8)
    return fig


draw_sorted(digit_groups)
```

![cell output](results/2.png)

## Clothes

*(Not in the paper.)* The same with ten kinds of clothes, which are harder to tell apart. Here the
digits are the strangers.

## The same with clothes

<sub>**kind** python</sub>

```python
# @name The same with clothes
# @timeout 7200
on_clothes = groups(*clothes, (new_clothes[0], new_digits[0]), seed=50)
clothes_groups = judged(on_clothes, new_clothes[1])
clothes_table = clothes_groups.groupby(["way", "networks"], sort=False).mean()
clothes_table.drop(columns="group").reset_index().round(4)
```

**Output**

| way | networks | wrong | surprise | Brier | unsure of known | unsure of strangers | right when sure |
| --- | --- | --- | --- | --- | --- | --- | --- |
| plain | 1 | 10.86 | 0.3356 | 0.0162 | 0.1814 | 0.536 | 61.33 |
| plain | 5 | 9.37 | 0.2694 | 0.0136 | 0.2279 | 0.9287 | 79.61 |
| plain | 10 | 9.1 | 0.2605 | 0.0133 | 0.2359 | 0.9933 | 81.71 |
| pushed | 1 | 10.53 | 0.2922 | 0.0152 | 0.2543 | 0.8842 | 73.44 |
| pushed | 5 | 9.755 | 0.2677 | 0.0141 | 0.277 | 1.09 | 82.54 |
| pushed | 10 | 9.71 | 0.265 | 0.0139 | 0.2802 | 1.123 | 83.58 |
| noise | 1 | 11.09 | 0.344 | 0.0165 | 0.1818 | 0.5438 | 61.36 |
| noise | 5 | 9.47 | 0.2714 | 0.0138 | 0.2312 | 0.9111 | 78.16 |
| noise | 10 | 9.3 | 0.2622 | 0.0134 | 0.2385 | 0.969 | 80.3 |
| dropout 0.1 | 1 | 11.88 | 0.3384 | 0.0172 | 0.2309 | 0.6478 | 64.08 |
| dropout 0.1 | 5 | 11.19 | 0.3127 | 0.0161 | 0.2527 | 0.8217 | 72.69 |
| dropout 0.1 | 10 | 11.05 | 0.308 | 0.016 | 0.256 | 0.8497 | 73.92 |
| dropout 0.5 | 1 | 14.78 | 0.4228 | 0.0211 | 0.378 | 0.9027 | 68.54 |
| dropout 0.5 | 5 | 12.84 | 0.3646 | 0.0185 | 0.4366 | 1.237 | 82.93 |
| dropout 0.5 | 10 | 12.61 | 0.3599 | 0.0183 | 0.4458 | 1.294 | 85.27 |

## Is it the number of networks?

*(Not in the paper.)* Five networks have five times as many weights as one. So here is one large
network with as many. And a single network is often too sure of itself, which one number can mend:
divide its scores by a *heat* that is found on other new pictures ([Guo and
others](https://arxiv.org/abs/1706.04599), 2017). [Ashukha and
others](https://arxiv.org/abs/2002.06470) showed in 2020 that ways should only be compared after
that.

## One large network, and one that is told to be less sure

<sub>**kind** python</sub>

```python
# @name One large network, and one that is told to be less sure
# @timeout 7200
from scipy.optimize import minimize_scalar

LARGE = (784, 600, 600, 600, 10)  # as many weights as five of the others


def cooled(chance, heat):
    """The same answer, less sure for a heat above one."""
    said = np.exp(np.log(np.clip(chance, 1e-30, 1)) / heat)
    return said / said.sum(axis=1, keepdims=True)


def heated(chance, y):
    """Find the heat on one half of the new pictures, and judge the other half with it. Then the
    other way round."""
    out = np.empty_like(chance)
    halves = np.arange(len(y)) % 2 == 0
    for fit in (halves, ~halves):
        best = minimize_scalar(
            lambda heat, fit=fit: measures(cooled(chance[fit], heat), y[fit])["surprise"],
            bounds=(0.2, 10),
            method="bounded",
        )
        out[~fit] = cooled(chance[~fit], best.x)
    return out


def compare(answers, x, y, new_x, new_y, seed):
    large = teach(x, y, jax.random.key(seed), nets=3, sizes=LARGE)
    ways = {
        "one network": [some[0] for way, many, _, some in answers if (way, many) == ("plain", 1)],
        "one large network": list(np.asarray(chances(large, new_x))),
        "five networks": [some[0] for way, many, _, some in answers if (way, many) == ("plain", 5)],
    }
    rows = []
    for way, group in ways.items():
        for heat in (False, True):
            each = [measures(heated(one, new_y) if heat else one, new_y) for one in group]
            rows.append({"way": way, "heat fitted": heat} | pd.DataFrame(each).mean().to_dict())
    return rows


fair = pd.concat(
    {
        "digits": pd.DataFrame(compare(on_digits, *digits, *new_digits, 70)),
        "clothes": pd.DataFrame(compare(on_clothes, *clothes, *new_clothes, 80)),
    },
    names=["pictures"],
).reset_index(level=0)
fair.round(4)
```

**Output**

| pictures | way | heat fitted | wrong | surprise | Brier |
| --- | --- | --- | --- | --- | --- |
| digits | one network | False | 1.936 | 0.071 | 0.0031 |
| digits | one network | True | 1.936 | 0.0622 | 0.0029 |
| digits | one large network | False | 2.043 | 0.0776 | 0.0033 |
| digits | one large network | True | 2.043 | 0.064 | 0.0031 |
| digits | five networks | False | 1.333 | 0.0428 | 0.0021 |
| digits | five networks | True | 1.333 | 0.0429 | 0.002 |
| clothes | one network | False | 10.86 | 0.3356 | 0.0162 |
| clothes | one network | True | 10.86 | 0.3039 | 0.0156 |
| clothes | one large network | False | 10.48 | 0.3451 | 0.0158 |
| clothes | one large network | True | 10.48 | 0.2991 | 0.0152 |
| clothes | five networks | False | 9.37 | 0.2694 | 0.0136 |
| clothes | five networks | True | 9.37 | 0.2667 | 0.0137 |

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


def clearly(way, other):
    """On which tables is the first less surprised than the second, by more than twice the standard
    error over the splits?"""
    wide = runs.pivot(index=["table", "split"], columns="way", values="surprise")
    gap = (wide[other] - wide[way]).groupby("table", sort=False)
    return (gap.mean() > 2 * gap.std() / np.sqrt(gap.count())).loc[list(TABLES)]


def group(rows, way, many, measure):
    """That measure for each group of so many networks."""
    return rows[(rows["way"] == way) & (rows["networks"] == many)][measure].to_numpy()


def ahead(rows, one, other, measure, high=False):
    """Is every group on one side better than every group on the other?"""
    one, other = group(rows, *one, measure), group(rows, *other, measure)
    return one.min() > other.max() if high else one.max() < other.min()


def avg(rows, way, many, measure, digits=3):
    return f"{group(rows, way, many, measure).mean():.{digits}f}"


THREE = ("wrong", "surprise", "Brier")
DROPPED = ("dropout 0.1", "dropout 0.5")


def on_pictures(rows):
    """The five claims about pictures: what was found, and one mark for each thing looked at."""
    best = min(DROPPED, key=lambda way: group(rows, way, 10, "surprise").mean())
    return {
        "more": (
            f"{avg(rows, 'plain', 1, 'wrong', 2)}% wrong with one, "
            f"{avg(rows, 'plain', 10, 'wrong', 2)}% with ten; surprise "
            f"{avg(rows, 'plain', 1, 'surprise')} and {avg(rows, 'plain', 10, 'surprise')}",
            [ahead(rows, ("plain", 10), ("plain", 1), m) for m in THREE],
        ),
        "dropout": (
            f"surprise {avg(rows, 'plain', 5, 'surprise')} with five networks, "
            f"{avg(rows, best, 5, 'surprise')} with five passes; "
            f"{avg(rows, 'plain', 5, 'wrong', 2)} and {avg(rows, best, 5, 'wrong', 2)}% wrong",
            [
                all(ahead(rows, ("plain", many), (way, many), m) for way in DROPPED)
                for m in THREE
                for many in (5, 10)
            ],
        ),
        "pushed": (
            "surprise of five: "
            + ", ".join(
                f"{avg(rows, way, 5, 'surprise')} {name}"
                for way, name in (
                    ("plain", "as they come"),
                    ("noise", "with noise"),
                    ("pushed", "with the worst push"),
                )
            ),
            [ahead(rows, ("pushed", 5), (way, 5), "surprise") for way in ("plain", "noise")],
        ),
        "strangers": (
            "unsure "
            + ", ".join(avg(rows, "plain", many, "unsure of strangers", 2) for many in MANY)
            + f" with 1, 5 and 10 networks, {avg(rows, best, 10, 'unsure of strangers', 2)} with "
            "ten passes",
            [
                ahead(rows, ("plain", 5), ("plain", 1), "unsure of strangers", True),
                ahead(rows, ("plain", 10), ("plain", 5), "unsure of strangers", True),
                *(
                    ahead(rows, ("plain", 10), (w, 10), "unsure of strangers", True)
                    for w in DROPPED
                ),
            ],
        ),
        "sure": (
            f"right on {avg(rows, 'plain', 10, 'right when sure', 1)}% when sure, "
            f"{avg(rows, best, 10, 'right when sure', 1)}% with dropout",
            [
                group(rows, "plain", 10, "right when sure").mean()
                >= group(rows, way, 10, "right when sure").mean() + 5
                for way in DROPPED
            ],
        ),
    }


by_digits, by_clothes = on_pictures(digit_groups), on_pictures(clothes_groups)
better, worse = clearly("log score", "dropout"), clearly("dropout", "log score")
spread_helps = clearly("log score", "squares")
claims = pd.DataFrame(
    [
        (
            "A network should learn how unsure it is, not have it read off how others differ",
            f"clearly less surprised on {spread_helps.sum()} of {len(TABLES)} tables",
            word(spread_helps),
        ),
        (
            "On tables of numbers, five networks are as good as dropout or better",
            f"clearly better on {better.sum()} of {len(TABLES)} tables, clearly worse on "
            f"{worse.sum()}",
            word([not worse.any(), better.sum() >= len(TABLES) / 2]),
        ),
        ("More networks make fewer mistakes, and are less surprised", *by_digits["more"]),
        ("They are much better than dropout with as many passes", *by_digits["dropout"]),
        ("Pictures pushed the worst way help, more than noise does", *by_digits["pushed"]),
        (
            "They are less sure about strangers, the more so with more networks",
            *by_digits["strangers"],
        ),
        ("Where they are sure, they can be trusted more than dropout", *by_digits["sure"]),
        ("It works on street numbers and on ImageNet too", "", "not tested"),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims["verdict"] = [v if isinstance(v, str) else word(v) for v in claims["verdict"]]
claims
```

**Output**

| the paper says | here | verdict |
| --- | --- | --- |
| A network should learn how unsure it is, not have it read off how others differ | clearly less surprised on 5 of 8 tables | in part |
| On tables of numbers, five networks are as good as dropout or better | clearly better on 7 of 8 tables, clearly worse on 1 | in part |
| More networks make fewer mistakes, and are less surprised | 1.94% wrong with one, 1.36% with ten; surprise 0.071 and 0.040 | holds |
| They are much better than dropout with as many passes | surprise 0.043 with five networks, 0.061 with five passes; 1.33 and 1.85% wrong | holds |
| Pictures pushed the worst way help, more than noise does | surprise of five: 0.043 as they come, 0.043 with noise, 0.037 with the worst push | holds |
| They are less sure about strangers, the more so with more networks | unsure 0.37, 0.71, 0.77 with 1, 5 and 10 networks, 0.62 with ten passes | in part |
| Where they are sure, they can be trusted more than dropout | right on 79.0% when sure, 71.9% with dropout | in part |
| It works on street numbers and on ImageNet too |  | not tested |

## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. No mark was changed.
What differs from the paper, and what was settled later:

- **Eight tables of the paper's ten.** Boston housing is left out, because one of its columns is
  made from race. The year of a song is left out for its size.
- **How fast each way learns** is chosen here on rows held back. The paper gives 0.1 for all, and in
  a trial that made networks taught by the log score fly apart. The dropout network also chooses how
  much to drop and how much noise to expect, as in its own paper.
- **The strangers** are handwritten letters, not letters in many fonts, which could not be had from
  a place that this notebook can reach.
- **Clearly better** means, for the tables, by more than two standard errors over the splits. For
  the pictures, every group of networks on one side must be better than every group on the other.
- **After the code review** two things changed. Dropout is judged with averages and spreads that
  were taken with numbers left out, and the spread of a mix is added up in a way that cannot round
  to zero. No verdict changed.
- **Street numbers and ImageNet** need far more computing than this.

A cell that says *not tested* is one that this notebook cannot answer.

## The main claims, tested

<sub>**kind** python</sub>

```python
# @name The main claims, tested
NOTHING = ("", "not tested")
WHERE = (
    "section 3.2; figure 1; table 2",
    "section 3.3; table 1",
    "section 3.4; figure 2",
    "section 3.4; figure 2",
    "section 3.4; figure 2",
    "section 3.5; figure 3",
    "section 3.6; figure 6",
    "sections 3.4 and 3.5",
)
BEYOND = {
    2 + n: (f"clothes: {by_clothes[what][0]}", word(by_clothes[what][1]))
    for n, what in enumerate(("more", "dropout", "pushed", "strangers", "sure"))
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
| A network should learn how unsure it is, not have it read off how others differ | section 3.2; figure 1; table 2 | clearly less surprised on 5 of 8 tables | in part |  | not tested |
| On tables of numbers, five networks are as good as dropout or better | section 3.3; table 1 | clearly better on 7 of 8 tables, clearly worse on 1 | in part |  | not tested |
| More networks make fewer mistakes, and are less surprised | section 3.4; figure 2 | 1.94% wrong with one, 1.36% with ten; surprise 0.071 and 0.040 | holds | clothes: 10.86% wrong with one, 9.10% with ten; surprise 0.336 and 0.260 | holds |
| They are much better than dropout with as many passes | section 3.4; figure 2 | surprise 0.043 with five networks, 0.061 with five passes; 1.33 and 1.85% wrong | holds | clothes: surprise 0.269 with five networks, 0.313 with five passes; 9.37 and 11.19% wrong | holds |
| Pictures pushed the worst way help, more than noise does | section 3.4; figure 2 | surprise of five: 0.043 as they come, 0.043 with noise, 0.037 with the worst push | holds | clothes: surprise of five: 0.269 as they come, 0.271 with noise, 0.268 with the worst push | in part |
| They are less sure about strangers, the more so with more networks | section 3.5; figure 3 | unsure 0.37, 0.71, 0.77 with 1, 5 and 10 networks, 0.62 with ten passes | in part | clothes: unsure 0.54, 0.93, 0.99 with 1, 5 and 10 networks, 0.85 with ten passes | in part |
| Where they are sure, they can be trusted more than dropout | section 3.6; figure 6 | right on 79.0% when sure, 71.9% with dropout | in part | clothes: right on 81.7% when sure, 73.9% with dropout | in part |
| It works on street numbers and on ImageNet too | sections 3.4 and 3.5 |  | not tested |  | not tested |

## Use it

- **Your own table.** Add it to `TABLES`, choose its settings with `choose`, and `results` gives the
  surprise and the misses on new rows for each way.
- **Your own sorter.** Train the same network five times, each from its own start, and average the
  chances they give. That is all there is to it. `measures` gives the three scores.
- **Compare fairly.** Give each way its own learning rate, and look at one network that is as large
  as the five together, and one with its heat fitted, before you credit the number of networks.
- **Cite the paper** for the idea: Lakshminarayanan, Pritzel and Blundell, *Simple and Scalable
  Predictive Uncertainty Estimation using Deep Ensembles*, NeurIPS 2017. Cite this notebook for the
  check.

*Data: tables of the [UCI Machine Learning Repository](https://archive.ics.uci.edu), from the
[code for the paper on dropout](https://github.com/yaringal/DropoutUncertaintyExps) by Gal and
Ghahramani. [MNIST](https://ossci-datasets.s3.amazonaws.com/mnist/) of LeCun, Cortes and Burges,
[EMNIST](https://www.nist.gov/itl/products-and-services/emnist-dataset) of Cohen and others, and
[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) of Zalando Research.*
