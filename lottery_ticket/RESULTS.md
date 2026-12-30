# The Lottery Ticket Hypothesis, rebuilt

Jonathan Frankle and Michael Carbin, ICLR 2019 ([paper](https://arxiv.org/abs/1803.03635)).

Nine tenths of a trained network's weights can be removed, and it still works. So why not train the
small network from the start? That was known to go badly. *The Lottery Ticket Hypothesis: Finding
Sparse, Trainable Neural Networks* says that it goes well if every weight that is left starts from
the value it had in the large network. A large network is then like a stack of lottery tickets: some
small network in it happened to draw a good start. The paper calls that one a *winning ticket*.

This notebook writes the network and the pruning in a few lines each, repeats the paper's test on
handwritten digits, and then asks what makes a ticket win: its places, the size of its first
weights, or only their signs.

**What came out**

- It holds. With 21% of its weights the network is at its best after 2,480 steps in place of 4,400,
  44% sooner, where the paper has 38%. With 13.5% it gets 98.34% of new digits right, and the whole
  network 97.90%. With 3.6% it is about where the whole network is.
- The start matters. Give the same small network new random weights, and at 21% it takes 2.9 times
  as long and is 0.4 points worse.
- Most of that is in the signs. Keep only whether each weight starts above or below 0, draw its size
  anew, and at 13.5% it gets 98.17% right, between the ticket's 98.34% and the 97.77% with new
  weights. At 3.6% it is 97.85%, between 98.03 and 97.04%.
- A ticket is not just a list of the pixels worth looking at. Leave each pixel as many weights as it
  has in the ticket, but lead them to random neurons, and the network does hardly better than with
  weights at random places.
- Pruning once, not round by round, also gives a winning ticket at 21%: 98.19% right, after 3,680
  steps. At 13.5% it is still better than the whole network, but no longer sooner. At 3.6% it is
  behind on both.
- On pictures of clothes, which the paper did not try, it holds too: sooner, and 0.7 points better
  with 13.5% of the weights.

This is the smallest of the paper's networks, on easy pictures. Its larger ones, on photos, were not
tested here. For networks larger still,
[Frankle and others (2020)](https://arxiv.org/abs/1912.05671) found that the weights have to go back
to an early moment of training, not to the very start. That the signs count most was found by
[Zhou and others (2019)](https://arxiv.org/abs/1905.01067).

Press **Run All**. The first run downloads 42 MB. The rest takes about 55 minutes on four cores.

## Read the digits, and pictures of clothes

<sub>**kind** python</sub>

```python
# @name Read the digits, and pictures of clothes
# @fetch digits_train https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz
# @fetch digits_train_labels https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz
# @fetch digits_test https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz
# @fetch digits_test_labels https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz
# @fetch clothes_train https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/train-images-idx3-ubyte.gz
# @fetch clothes_train_labels https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/train-labels-idx1-ubyte.gz
# @fetch clothes_test https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/t10k-images-idx3-ubyte.gz
# @fetch clothes_test_labels https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/t10k-labels-idx1-ubyte.gz
import gzip

import numpy as np
import pandas as pd


def numbers(path, header):
    return np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8, offset=header)


def in_parts(train, train_labels, test, test_labels):
    """Each picture is a row of 28 x 28 = 784 pixels. As in the paper, 5,000 of the pictures to
    learn from are set aside to check on."""
    pictures, answers = numbers(train, 16).reshape(-1, 784), numbers(train_labels, 8)
    order = np.random.default_rng(0).permutation(len(answers))
    check, learn = order[:5000], order[5000:]
    return {
        "train": (pictures[learn], answers[learn]),
        "check": (pictures[check], answers[check]),
        "test": (numbers(test, 16).reshape(-1, 784), numbers(test_labels, 8)),
    }


pictures = {
    "digits": in_parts(digits_train, digits_train_labels, digits_test, digits_test_labels),
    "clothes": in_parts(clothes_train, clothes_train_labels, clothes_test, clothes_test_labels),
}
pd.DataFrame(
    [
        {"pictures of": name, **{f"to {part}": len(d[part][1]) for part in d}}
        for name, d in pictures.items()
    ]
).rename(columns={"to train": "to learn from", "to check": "to check on", "to test": "to test on"})
```

**Output**

| pictures of | to learn from | to check on | to test on |
| --- | --- | --- | --- |
| digits | 55000 | 5000 | 10000 |
| clothes | 55000 | 5000 | 10000 |

## The network, and how it is pruned

The network has 784 pixels coming in, layers of 300 and 100 neurons, and ten answers: 266,200
weights in all. It learns with Adam from 60 pictures at a time, as in the paper.

One round goes like this. Train the network. In each layer, drop the fifth of the weights that
ended up closest to 0, a tenth in the last layer. Put every weight that is left back to the value it
had before any training. What is left is a *ticket*. Train it, and go on. After 15 rounds 3.6% of
the weights are left.

Every 200 steps the network is checked on 5,000 pictures set aside. The step with the lowest loss on
those is its *best step*, where training would stop early. The paper uses it for how fast a network
learns.

## A network that learns with some of its weights gone

<sub>**kind** python</sub>

```python
# @name A network that learns with some of its weights gone
SIZES = [784, 300, 100, 10]
OFTEN = 200  # Steps between two looks at the validation pictures.


def first_weights(seed):
    """Glorot's random start: the wider a layer, the smaller its weights. Offsets start at 0."""
    draw = np.random.default_rng(seed)
    return [
        draw.normal(0, (2 / (wide + high)) ** 0.5, (wide, high)).astype("f4")
        for wide, high in zip(SIZES, SIZES[1:], strict=False)
    ]


def outputs(weights, offsets, pictures):
    """What every layer gives for these pictures; the last is the scores of the ten answers."""
    active = [pictures]
    for depth, (weight, offset) in enumerate(zip(weights, offsets, strict=True)):
        given = active[-1] @ weight + offset
        if depth < len(weights) - 1:
            np.maximum(given, 0, out=given)
        active.append(given)
    return active


def judge(weights, offsets, pictures, answers):
    """The average loss, and how many answers in a hundred are right."""
    scores = outputs(weights, offsets, pictures)[-1]
    scores = scores - scores.max(axis=1, keepdims=True)
    right_score = scores[np.arange(len(answers)), answers]
    loss = np.log(np.exp(scores).sum(axis=1)) - right_score
    return float(loss.mean()), float((scores.argmax(axis=1) == answers).mean() * 100)


class Adam:
    """Adam for the numbers it is given, with the averages kept away from tiny numbers that
    processors are slow at."""

    def __init__(self, size, rate):
        self.rate, self.step = rate, 0
        self.mean, self.square, self.move = (np.zeros(size, "f4") for _ in range(3))

    def __call__(self, slope):
        self.step += 1
        slope += np.float32(1e-15)
        self.mean *= np.float32(0.9)
        np.multiply(slope, np.float32(0.1), out=self.move)
        self.mean += self.move
        self.square *= np.float32(0.999)
        slope *= slope
        slope *= np.float32(0.001)
        self.square += slope
        np.sqrt(self.square, out=self.move)
        self.move += np.float32(1e-8)
        np.divide(self.mean, self.move, out=self.move)
        self.move *= np.float32(self.rate * (1 - 0.999**self.step) ** 0.5 / (1 - 0.9**self.step))
        return self.move


def train(first, keep, pictures, steps, seed, rate=0.0012, batch=60):
    """Train from these first weights, with only the weights in *keep*, which a layer lists as
    places in its flattened table. Gives what was measured, and the last weights."""
    train_x, train_y = pictures["train"]
    check_x, check_y = pictures["check"]
    draw = np.random.default_rng(seed)
    weights = [np.zeros_like(w) for w in first]
    kept = [start.ravel()[places] for start, places in zip(first, keep, strict=True)]
    for weight, values, places in zip(weights, kept, keep, strict=True):
        weight.ravel()[places] = values
    offsets = [np.zeros(high, "f4") for high in SIZES[1:]]
    weight_rules = [Adam(len(places), rate) for places in keep]
    offset_rules = [Adam(len(offset), rate) for offset in offsets]
    history, best = [], None
    rows = np.arange(batch)
    order, at = draw.permutation(len(train_y)), 0
    for step in range(1, steps + 1):
        if at + batch > len(order):
            order, at = draw.permutation(len(train_y)), 0
        chosen = order[at : at + batch]
        at += batch
        active = outputs(weights, offsets, train_x[chosen])
        scores = active[-1]
        miss = np.exp(scores - scores.max(axis=1, keepdims=True))
        miss /= miss.sum(axis=1, keepdims=True)
        miss[rows, train_y[chosen]] -= 1
        miss /= np.float32(batch)
        for depth in (2, 1, 0):
            slope = (active[depth].T @ miss).ravel().take(keep[depth])
            offset_slope = miss.sum(axis=0)
            if depth:
                miss = (miss @ weights[depth].T) * (active[depth] > 0)
            kept[depth] -= weight_rules[depth](slope)
            weights[depth].ravel()[keep[depth]] = kept[depth]
            offsets[depth] -= offset_rules[depth](offset_slope)
        if step % OFTEN == 0:
            loss, right = judge(weights, offsets, check_x, check_y)
            history.append((loss, right))
            if best is None or loss < best[0]:
                best = (loss, step, [w.copy() for w in weights], [o.copy() for o in offsets])
    _, best_step, best_weights, best_offsets = best
    return {
        "best step": best_step,
        "test at best": judge(best_weights, best_offsets, *pictures["test"])[1],
        "test at end": judge(weights, offsets, *pictures["test"])[1],
        "train at end": judge(weights, offsets, train_x, train_y)[1],
        "check loss": [round(loss, 5) for loss, _ in history],
        "check right": [round(right, 2) for _, right in history],
    }, weights
```

## Which weights stay

<sub>**kind** python</sub>

```python
# @name Which weights stay
import os

from joblib import Parallel, delayed, parallel_config

STEPS = 30_000  # The paper trains for 50,000.
SHARES = [0.2, 0.2, 0.1]  # What each layer loses in a round. The last one loses half as much.
SHAPES = list(zip(SIZES, SIZES[1:], strict=False))


def as_places(masks):
    """The weights that stay, from a yes or no for each, as places in each layer's table."""
    return [
        np.flatnonzero(np.unpackbits(m, count=w * h))
        for m, (w, h) in zip(masks, SHAPES, strict=True)
    ]


def as_masks(keep):
    """The same as bits, which take little room."""
    masks = []
    for places, (wide, high) in zip(keep, SHAPES, strict=True):
        mask = np.zeros(wide * high, bool)
        mask[places] = True
        masks.append(np.packbits(mask))
    return masks


def without_smallest(keep, weights, counts):
    """Of the weights in *keep*, the *counts* of each layer that ended up furthest from 0."""
    smaller = []
    for places, weight, count in zip(keep, weights, counts, strict=True):
        far = np.abs(weight.ravel()[places])
        smaller.append(np.sort(places[np.argsort(far, kind="stable")[len(far) - count :]]))
    return smaller


def after_a_round(keep, weights):
    counts = [round(len(p) * (1 - share)) for p, share in zip(keep, SHARES, strict=True)]
    return without_smallest(keep, weights, counts)


def share_left(keep):
    """Of all the weights, how many in a hundred stay."""
    return 100 * sum(map(len, keep)) / sum(w * h for w, h in SHAPES)


def ready(parts):
    """Pixels from 0 to 1, as the network wants them."""
    return {name: (x.astype("f4") / np.float32(255), y) for name, (x, y) in parts.items()}


def side_by_side(function, jobs):
    """Run the jobs on every core, one thread each."""
    with parallel_config(backend="loky", inner_max_num_threads=1):
        return Parallel(n_jobs=os.cpu_count())(delayed(function)(*job) for job in jobs)


rounds = []
```

## Train, prune, go back to the first weights, and again

<sub>**kind** python  ·  **loop** max_iter=16 carry=rounds</sub>

```python
# @name Train, prune, go back to the first weights, and again
# @loop max_iter=16 carry=rounds
# @timeout 3600
TRIALS = {"digits": range(5), "clothes": range(3)}
LAST = {"digits": 15, "clothes": 9}
number = len({done["round"] for done in rounds})
earlier = {
    (done["pictures"], done["trial"]): done for done in rounds if done["round"] == number - 1
}


def one_round(name, trial, parts, masks):
    """Train what is left of the network from its first weights, then take more of it away."""
    keep = as_places(masks) if masks else [np.arange(w * h) for w, h in SHAPES]
    seen, last = train(first_weights(trial), keep, parts, STEPS, seed=[trial, number])
    return {
        "pictures": name,
        "trial": trial,
        "round": number,
        "left, %": share_left(keep),
        **seen,
        "keep": as_masks(keep),
        "next": as_masks(after_a_round(keep, last)),
        # Pruning once goes by the whole network's last weights.
        "last": last if number == 0 and name == "digits" else None,
    }


jobs = []
for name in ("digits", "clothes"):
    if number <= LAST[name]:
        parts = ready(pictures[name])
        for trial in TRIALS[name]:
            before = earlier.get((name, trial))
            jobs.append((name, trial, parts, before and before["next"]))
rounds = rounds + side_by_side(one_round, jobs)
```

## Smaller, sooner, better

Five networks of their own, 30,000 steps each. The first row is the whole network.

## Round by round

<sub>**kind** python</sub>

```python
# @name Round by round
import pandas as pd

NUMBERS = ["best step", "test at best", "test at end", "train at end"]
PLAIN = ["trial", "round", "left, %", *NUMBERS, "check right"]

tickets = pd.DataFrame(
    [{"pictures": done["pictures"], **{key: done[key] for key in PLAIN}} for done in rounds]
)
by_round = tickets.groupby(["pictures", "round"], sort=False)[["left, %", *NUMBERS]].mean()
by_round.loc["digits"].reset_index(drop=True).round(2)
```

**Output**

| left, % | best step | test at best | test at end | train at end |
| --- | --- | --- | --- | --- |
| 100 | 4400 | 97.9 | 98.09 | 99.83 |
| 80.04 | 5240 | 98 | 98.02 | 99.82 |
| 64.06 | 4160 | 98.01 | 98.17 | 99.9 |
| 51.28 | 3040 | 98.09 | 98.12 | 99.91 |
| 41.05 | 2440 | 98.15 | 98.32 | 99.96 |
| 32.87 | 2720 | 98.18 | 98.32 | 99.99 |
| 26.32 | 2320 | 98.21 | 98.27 | 99.98 |
| 21.07 | 2480 | 98.35 | 98.32 | 99.98 |
| 16.88 | 2600 | 98.31 | 98.3 | 99.94 |
| 13.52 | 3240 | 98.34 | 98.43 | 100 |
| 10.83 | 2760 | 98.26 | 98.33 | 100 |
| 8.68 | 3160 | 98.24 | 98.18 | 99.91 |
| 6.95 | 3480 | 98.21 | 98.29 | 100 |
| 5.57 | 3840 | 98.16 | 98.21 | 100 |
| 4.47 | 3920 | 98.12 | 98.1 | 100 |
| 3.58 | 4600 | 98.03 | 97.92 | 99.94 |

## Change one thing

A ticket is three things: which weights stay, the values they start from, and a size. Each network
below is as small as a ticket, layer by layer, and has one of them changed:

- **New first weights.** The same places, with new random values.
- **Random places.** The first values of whatever weights are at places drawn at random.

These two are the paper's. In the figure, the line is the average of the five, and the band goes
from the lowest to the highest.

## The same small networks with something changed

<sub>**kind** python</sub>

```python
# @name The same small networks with something changed
# @timeout 3600
LOOKED_AT = [3, 7, 9, 15]


def changed(kind, ticket, whole):
    """The first weights and the places of a network as small as this winning ticket."""
    trial, keep = ticket["trial"], as_places(ticket["keep"])
    draw = np.random.default_rng([trial, ticket["round"], KINDS.index(kind)])
    first = first_weights(trial)
    fresh = first_weights([trial, ticket["round"], KINDS.index(kind)])
    if kind == "new first weights":
        first = fresh
    elif kind == "only the signs":
        first = [np.sign(old) * np.abs(new) for old, new in zip(first, fresh, strict=True)]
    elif kind == "random places":
        keep = [
            np.sort(draw.choice(w * h, len(places), replace=False))
            for places, (w, h) in zip(keep, SHAPES, strict=True)
        ]
    elif kind == "as many for each pixel":
        # Each pixel, or neuron, has as many weights as in the ticket, to neurons at random.
        mixed = []
        for places, (wide, high) in zip(keep, SHAPES, strict=True):
            mask = np.zeros((wide, high), bool)
            mask.ravel()[places] = True
            mixed.append(np.flatnonzero(draw.permuted(mask, axis=1)))
        keep = mixed
    elif kind == "pruned once":
        everything = [np.arange(w * h) for w, h in SHAPES]
        keep = without_smallest(everything, whole["last"], [len(places) for places in keep])
    return first, keep


def one_other(kind, ticket, whole, parts):
    first, keep = changed(kind, ticket, whole)
    seed = [ticket["trial"], ticket["round"], 1 + KINDS.index(kind)]
    seen, _ = train(first, keep, parts, STEPS, seed=seed)
    return {
        "network": kind,
        "trial": ticket["trial"],
        "round": ticket["round"],
        "left, %": share_left(keep),
        **seen,
    }


KINDS = [
    "new first weights",
    "only the signs",
    "random places",
    "as many for each pixel",
    "pruned once",
]
on_digits = [done for done in rounds if done["pictures"] == "digits"]
wholes = {done["trial"]: done for done in on_digits if done["round"] == 0}
parts = ready(pictures["digits"])
others = side_by_side(
    one_other,
    [
        (kind, ticket, wholes[ticket["trial"]], parts)
        for ticket in on_digits
        if ticket["round"] in LOOKED_AT
        for kind in KINDS
    ],
)
```

## Each network at four sizes

<sub>**kind** python</sub>

```python
# @name Each network at four sizes
runs = pd.concat(
    [
        tickets[tickets["pictures"] == "digits"].assign(network="winning ticket"),
        pd.DataFrame([{key: done[key] for key in ["network", *PLAIN]} for done in others]),
    ],
    ignore_index=True,
).drop(columns="pictures")
by_size = runs.groupby(["network", "round"], sort=False)[["left, %", *NUMBERS]].mean()


rows = []
for kind, at in by_size.groupby(level="network", sort=False):
    at = at.droplevel("network").loc[LOOKED_AT]
    sizes = [f"{left:.1f}%" for left in at["left, %"]]
    rows.append(
        {"network": kind}
        | {f"best step at {s}": int(step) for s, step in zip(sizes, at["best step"], strict=True)}
        | {f"right at {s}": round(y, 2) for s, y in zip(sizes, at["test at best"], strict=True)}
    )
pd.DataFrame(rows)
```

**Output**

| network | best step at 51.3% | best step at 21.1% | best step at 13.5% | best step at 3.6% | right at 51.3% | right at 21.1% | right at 13.5% | right at 3.6% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| winning ticket | 3040 | 2480 | 3240 | 4600 | 98.09 | 98.35 | 98.34 | 98.03 |
| new first weights | 5160 | 7200 | 7960 | 13560 | 97.95 | 97.95 | 97.77 | 97.04 |
| only the signs | 4080 | 4040 | 4000 | 6680 | 97.92 | 98.18 | 98.17 | 97.85 |
| random places | 4400 | 6960 | 10160 | 21760 | 97.79 | 97.6 | 97.48 | 95.92 |
| as many for each pixel | 4680 | 6960 | 10320 | 23520 | 97.84 | 97.67 | 97.58 | 95.97 |
| pruned once | 3800 | 3680 | 4880 | 14760 | 98.17 | 98.19 | 98.11 | 97.32 |

## Winning tickets, and small networks that did not win

<sub>**kind** python</sub>

```python
# @name Winning tickets, and small networks that did not win
import matplotlib.pyplot as plt

plt.style.use("strata")
SIZES_SHOWN = [100, 51, 21, 13, 7, 3.5]


def draw_sizes(runs, kinds):
    """The line is the average of the trials, the band goes from the lowest to the highest."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), layout="constrained")
    measures = {
        "best step": "steps until the best step",
        "test at best": "new digits right at the best step, %",
        "test at end": "new digits right at the end, %",
    }
    for ax, (measure, title) in zip(axes, measures.items(), strict=True):
        for color, kind in enumerate(kinds):
            # Every one of them starts from the whole network.
            rows = runs[
                (runs["network"] == kind)
                | ((runs["network"] == "winning ticket") & (runs["round"] == 0))
            ]
            at = rows.groupby("round")[[measure, "left, %"]].agg(["mean", "min", "max"])
            left, seen = at["left, %"]["mean"], at[measure]
            ax.plot(left, seen["mean"], "o-", color=f"C{color}", label=kind, markersize=4)
            ax.fill_between(left, seen["min"], seen["max"], color=f"C{color}", alpha=0.15, lw=0)
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_xticks(SIZES_SHOWN, [str(size) for size in SIZES_SHOWN])
        ax.minorticks_off()
        ax.set_xlabel("weights left, %")
        ax.set_title(title)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=len(kinds))
    return fig


draw_sizes(runs, ["winning ticket", "new first weights", "random places"])
```

![cell output](results/1.png)

## What makes a ticket win?

Three more, to take the ticket apart:

- **Only the signs.** Each weight starts with the sign it had, and a new random size. Zhou and
  others [asked this in 2019](https://arxiv.org/abs/1905.01067), and found that the sign is what
  counts.
- **As many for each pixel.** Each pixel, and each neuron, keeps as many weights as it has in the
  ticket, but they go to neurons drawn at random. The ticket then only says which pixels are
  worth looking at, not how to combine them.
- **Pruned once.** The whole network is trained and pruned a single time, down to the same size.
  This one is the paper's.

## What makes a ticket win

<sub>**kind** python</sub>

```python
# @name What makes a ticket win
plt.style.use("strata")
draw_sizes(
    runs,
    ["winning ticket", "only the signs", "as many for each pixel", "pruned once"],
)
```

![cell output](results/2.png)

## On other pictures

The paper goes on to photos and larger networks, which takes more computing than this notebook is
meant for. Here is the same network on Fashion-MNIST instead: ten kinds of clothes, as many pictures
of the same size, and harder to tell apart. Three networks, nine rounds.

The last column is another clock. The best step says when a network starts to learn its pictures by
heart as much as how fast it learns. So this one counts the steps until a network gets as many
checked pictures right as the whole one does at its best step.

## The same on pictures of clothes

<sub>**kind** python</sub>

```python
# @name The same on pictures of clothes
clothes = by_round.loc["clothes"]


def steps_to_match(tickets):
    """Another clock: steps until as many checked pictures are right as the whole network has at
    its best step. None if that never comes."""
    every = STEPS // len(tickets["check right"].iloc[0])
    wanted = {
        done["trial"]: done["check right"][done["best step"] // every - 1]
        for _, done in tickets[tickets["round"] == 0].iterrows()
    }
    rows = []
    for _, done in tickets.iterrows():
        there = np.array(done["check right"]) >= wanted[done["trial"]]
        steps = (there.argmax() + 1) * every if there.any() else None
        rows.append({"trial": done["trial"], "round": done["round"], "steps": steps})
    return pd.DataFrame(rows).pivot_table(index="round", columns="trial", values="steps")


by_clock = {
    name: steps_to_match(tickets[tickets["pictures"] == name]).mean(axis=1)
    for name in ("digits", "clothes")
}
clothes_table = clothes.assign(**{"steps to match the whole": by_clock["clothes"]})
clothes_table.round(2).reset_index(drop=True)
```

**Output**

| left, % | best step | test at best | test at end | train at end | steps to match the whole |
| --- | --- | --- | --- | --- | --- |
| 100 | 8867 | 88.63 | 89.1 | 95.88 | 7200 |
| 80.04 | 8133 | 88.88 | 88.92 | 96.13 | 6600 |
| 64.06 | 8533 | 88.93 | 89.15 | 96.56 | 6467 |
| 51.28 | 6933 | 89 | 89.09 | 96.89 | 5200 |
| 41.05 | 6133 | 88.9 | 89.27 | 97.51 | 4133 |
| 32.87 | 6000 | 89.18 | 89.28 | 97.79 | 4067 |
| 26.32 | 6533 | 89.35 | 89.35 | 98.01 | 3467 |
| 21.07 | 5200 | 89.21 | 89.47 | 98.46 | 3933 |
| 16.88 | 5533 | 89.36 | 89.36 | 98.71 | 3867 |
| 13.52 | 5467 | 89.33 | 89.33 | 98.56 | 3733 |

## As long as the paper trains

All of the above stops after 30,000 steps, to save time. The paper's last claim is about networks
trained for 50,000, when they know every digit they learned from. So here are the whole network and
the tickets at 21% and 13.5% for as long as that.

## As long as the paper trains

<sub>**kind** python</sub>

```python
# @name As long as the paper trains
# @timeout 3600
PAPER_STEPS = 50_000


def one_longer(ticket, parts):
    keep = as_places(ticket["keep"])
    seed = [ticket["trial"], ticket["round"], 9]
    seen, _ = train(first_weights(ticket["trial"]), keep, parts, PAPER_STEPS, seed=seed)
    return {"trial": ticket["trial"], "round": ticket["round"], **seen}


parts = ready(pictures["digits"])
longer = side_by_side(
    one_longer,
    [(done, parts) for done in on_digits if done["round"] in (0, 7, 9)],
)
long_table = pd.DataFrame(longer).groupby("round")[NUMBERS].mean()
long_table.insert(0, "left, %", by_size.loc["winning ticket", "left, %"])
long_table.round(2).reset_index(drop=True)
```

**Output**

| left, % | best step | test at best | test at end | train at end |
| --- | --- | --- | --- | --- |
| 100 | 4520 | 97.93 | 98.2 | 99.91 |
| 21.07 | 2560 | 98.24 | 98.38 | 100 |
| 13.52 | 3000 | 98.3 | 98.38 | 99.99 |

## Next to the paper

*Best step* and *right* are averages of five networks, on new digits.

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


def gap(better, worse, measure):
    """How far one set of trials is above another, and the standard error of that."""
    away = better.set_index("trial")[measure] - worse.set_index("trial")[measure]
    return away.mean(), away.std() / len(away) ** 0.5


def matches(table, rounds_seen):
    """Two marks a size: no slower than the whole network, and no less accurate."""
    whole = table.loc[0]
    return [
        mark
        for number in rounds_seen
        for mark in (
            table.loc[number, "best step"] <= whole["best step"],
            table.loc[number, "test at best"] >= whole["test at best"],
        )
    ]


def sooner(table, number):
    return 100 * (1 - table.loc[number, "best step"] / table.loc[0, "best step"])


def higher(table, number, measure="test at best"):
    return table.loc[number, measure] - table.loc[0, measure]


ticket = by_size.loc["winning ticket"]
fresh = by_size.loc["new first weights"]
at_random = by_size.loc["random places"]
once = by_size.loc["pruned once"]
faster = fresh.loc[7, "best step"] / ticket.loc[7, "best step"]
better = ticket.loc[7, "test at best"] - fresh.loc[7, "test at best"]
over_once = ticket["test at best"] - once["test at best"]

claims = pd.DataFrame(
    [
        (
            "At 21% and at 13.5% of the weights it is no slower than the whole network and no "
            "less accurate",
            f"best step {ticket.loc[7, 'best step']:,.0f} and {ticket.loc[9, 'best step']:,.0f}, "
            f"whole {ticket.loc[0, 'best step']:,.0f}; right {ticket.loc[7, 'test at best']:.2f} "
            f"and {ticket.loc[9, 'test at best']:.2f}%, whole {ticket.loc[0, 'test at best']:.2f}%",
            word(matches(ticket, [7, 9])),
        ),
        (
            "It learns 38% sooner at 21%, and is over 0.3 points better at 13.5%",
            f"{sooner(ticket, 7):.0f}% sooner, {higher(ticket, 9):+.2f} points",
            word([sooner(ticket, 7) >= 19, higher(ticket, 9) >= 0.15]),
        ),
        (
            "With new first weights the same small network is 2.51 times slower at 21%, and half "
            "a point worse",
            f"{faster:.2f} times, {better:.2f} points",
            word([faster >= 1.5, better >= 0.25]),
        ),
        (
            "Networks with random places are slower and worse the smaller they are",
            f"best step {ticket.loc[0, 'best step']:,.0f} whole, "
            f"{at_random.loc[7, 'best step']:,.0f} at 21%, "
            f"{at_random.loc[15, 'best step']:,.0f} at 3.6%; right "
            f"{ticket.loc[0, 'test at best']:.2f}, {at_random.loc[7, 'test at best']:.2f} and "
            f"{at_random.loc[15, 'test at best']:.2f}%",
            word(
                [
                    at_random.loc[7, "best step"] > ticket.loc[0, "best step"],
                    at_random.loc[7, "test at best"] < ticket.loc[0, "test at best"],
                    at_random.loc[15, "best step"] > at_random.loc[7, "best step"],
                    at_random.loc[15, "test at best"] < at_random.loc[7, "test at best"],
                ]
            ),
        ),
        (
            "Pruning in many rounds gives better small networks than pruning once",
            f"{over_once[9]:+.2f} points at 13.5%, {over_once[15]:+.2f} at 3.6%",
            word([over_once[9] > 0, over_once[15] > 0]),
        ),
        (
            "At the end it still does better on new digits, up to 0.35 points, with every digit "
            "it learned from right",
            f"{higher(long_table, 7, 'test at end'):+.2f} points at 21%, "
            f"{higher(long_table, 9, 'test at end'):+.2f} at 13.5%; right on its own "
            f"{long_table['train at end'].min():.2f}% or more",
            word(
                higher(long_table, number, "test at end") >= 0.15
                and long_table.loc[[0, number], "train at end"].min() >= 99.9
                for number in (7, 9)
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
| At 21% and at 13.5% of the weights it is no slower than the whole network and no less accurate | best step 2,480 and 3,240, whole 4,400; right 98.35 and 98.34%, whole 97.90% | holds |
| It learns 38% sooner at 21%, and is over 0.3 points better at 13.5% | 44% sooner, +0.45 points | holds |
| With new first weights the same small network is 2.51 times slower at 21%, and half a point worse | 2.90 times, 0.40 points | holds |
| Networks with random places are slower and worse the smaller they are | best step 4,400 whole, 6,960 at 21%, 21,760 at 3.6%; right 97.90, 97.60 and 95.92% | holds |
| Pruning in many rounds gives better small networks than pruning once | +0.23 points at 13.5%, +0.71 at 3.6% | holds |
| At the end it still does better on new digits, up to 0.35 points, with every digit it learned from right | +0.18 points at 21%, +0.18 at 13.5%; right on its own 99.91% or more | holds |

## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. What differs from the
paper, and what was settled later:

- The networks train for 30,000 steps, not 50,000, and are checked every 200 steps, not every 100.
  The best step comes well before the end, but for the smallest networks without the ticket's
  places, where it came as late as step 28,000.
- The last claim is tested on networks trained for 50,000 steps. That was added after the first
  results, and it makes a verdict better. After 30,000 steps the tickets were ahead by 0.23 and
  0.34 points, but the whole network had only 99.83% of its own digits right, and the mark asks
  for 99.9%, as the paper says that they all know theirs. At the paper's own length it has 99.91%.
- One small network with new weights was trained for each ticket, not three.

A cell that says *not tested* is one that this notebook cannot answer. The two claims about larger
networks on photos need far more computing.

## The main claims, tested

<sub>**kind** python</sub>

```python
# @name The main claims, tested
NOTHING = ("", "not tested")
own = claims["verdict"]
signs = by_size.loc["only the signs"]
won = runs[runs["network"] == "winning ticket"]
signed = runs[runs["network"] == "only the signs"]
over_signs = {
    number: gap(won[won["round"] == number], signed[signed["round"] == number], "test at best")
    for number in (9, 15)
}
clock = by_clock["digits"]

MAIN = [
    (
        "Trained alone from their first weights, much smaller networks inside a network match "
        "its accuracy in no more steps",
        "section 2; its figure 4",
        (claims["here"][0], own[0]),
        (
            f"clothes: best step {clothes.loc[7, 'best step']:,.0f} and "
            f"{clothes.loc[9, 'best step']:,.0f}, whole {clothes.loc[0, 'best step']:,.0f}; right "
            f"{clothes.loc[7, 'test at best']:.2f} and {clothes.loc[9, 'test at best']:.2f}%, "
            f"whole {clothes.loc[0, 'test at best']:.2f}%",
            word(matches(clothes, [7, 9])),
        ),
    ),
    (
        "They learn faster than the whole network and become more accurate",
        "section 2; its figures 3 and 4",
        (claims["here"][1], own[1]),
        (
            f"steps to reach what the whole network has at its best: {clock[0]:,.0f}, at 21% "
            f"{clock[7]:,.0f}, at 13.5% {clock[9]:,.0f}",
            word([clock[7] < clock[0], clock[9] < clock[0]]),
        ),
    ),
    (
        "Their first weights matter: with new ones they learn slower and worse",
        "section 2; its figure 4",
        (claims["here"][2], own[2]),
        (
            "against keeping only the sign of each first weight: "
            + ", ".join(
                f"{over_signs[number][0]:+.2f} points at {size} (standard error "
                f"{over_signs[number][1]:.2f})"
                for number, size in ((9, "13.5%"), (15, "3.6%"))
            ),
            word(mean > 2 * error for mean, error in over_signs.values()),
        ),
    ),
    (
        "Small networks with random places learn slower and worse the smaller they are",
        "section 1; its figure 1",
        (claims["here"][3], own[3]),
        NOTHING,
    ),
    (
        "Pruning over many rounds finds smaller winning tickets than pruning once",
        "section 2; its figure 4",
        (claims["here"][4], own[4]),
        NOTHING,
    ),
    (
        "Winning tickets generalize better",
        "section 2; its figure 4",
        (claims["here"][5], own[5]),
        (
            f"clothes: {higher(clothes, 7, 'test at end'):+.2f} points at 21%, "
            f"{higher(clothes, 9, 'test at end'):+.2f} at 13.5%",
            word(higher(clothes, number, "test at end") > 0 for number in (7, 9)),
        ),
    ),
    ("The same holds for convolutional networks", "section 3; its figure 5", NOTHING, NOTHING),
    (
        "Deeper networks need a slow start of the learning rate for tickets to be found",
        "section 4; its figures 7 and 8",
        NOTHING,
        NOTHING,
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
| Trained alone from their first weights, much smaller networks inside a network match its accuracy in no more steps | section 2; its figure 4 | best step 2,480 and 3,240, whole 4,400; right 98.35 and 98.34%, whole 97.90% | holds | clothes: best step 5,200 and 5,467, whole 8,867; right 89.21 and 89.33%, whole 88.63% | holds |
| They learn faster than the whole network and become more accurate | section 2; its figures 3 and 4 | 44% sooner, +0.45 points | holds | steps to reach what the whole network has at its best: 4,240, at 21% 1,440, at 13.5% 1,600 | holds |
| Their first weights matter: with new ones they learn slower and worse | section 2; its figure 4 | 2.90 times, 0.40 points | holds | against keeping only the sign of each first weight: +0.18 points at 13.5% (standard error 0.06), +0.18 points at 3.6% (standard error 0.05) | holds |
| Small networks with random places learn slower and worse the smaller they are | section 1; its figure 1 | best step 4,400 whole, 6,960 at 21%, 21,760 at 3.6%; right 97.90, 97.60 and 95.92% | holds |  | not tested |
| Pruning over many rounds finds smaller winning tickets than pruning once | section 2; its figure 4 | +0.23 points at 13.5%, +0.71 at 3.6% | holds |  | not tested |
| Winning tickets generalize better | section 2; its figure 4 | +0.18 points at 21%, +0.18 at 13.5%; right on its own 99.91% or more | holds | clothes: +0.38 points at 21%, +0.24 at 13.5% | holds |
| The same holds for convolutional networks | section 3; its figure 5 |  | not tested |  | not tested |
| Deeper networks need a slow start of the learning rate for tickets to be found | section 4; its figures 7 and 8 |  | not tested |  | not tested |

## Use it

- **Your own network.** `train(first, keep, pictures, steps, seed)` trains one from its first
  weights with only the weights in `keep`, and `after_a_round(keep, weights)` says which to keep
  next. Change `SIZES` for other layers.
- **To make a small network, prune in rounds.** Pruning once is far cheaper, and nearly as good down
  to a fifth of the weights. Below that, rounds win.
- **Keep the first weights.** Save them before training. If you kept only their signs, most of the
  gain is still there.
- **It saves no time by itself.** To find a ticket, the whole network has to be trained first, again
  and again. And most hardware is no faster with weights missing here and there.
- **Cite the paper** for the idea: Frankle and Carbin, *The Lottery Ticket Hypothesis: Finding
  Sparse, Trainable Neural Networks*, ICLR 2019. Cite this notebook for the check.

*Data: [MNIST](https://ossci-datasets.s3.amazonaws.com/mnist/) of LeCun, Cortes and Burges, and
[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) of Zalando Research.*
