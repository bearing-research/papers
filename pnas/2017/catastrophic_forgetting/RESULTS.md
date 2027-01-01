# Overcoming catastrophic forgetting in neural networks, rebuilt

James Kirkpatrick, Razvan Pascanu, Neil Rabinowitz and others, PNAS 2017
([paper](https://arxiv.org/abs/1612.00796)).

Teach a neural network one thing, then another, and it forgets the first. This paper's answer,
*elastic weight consolidation* (EWC), asks which weights the first task depends on, and holds
those in place with springs while the network learns the second. It is still a common
yardstick for newer methods.

This notebook rebuilds the paper's tests on handwritten digits in NumPy, down to its Figure 3,
and then asks what the paper did not: does it work on harder pictures, does it work when the
tasks ask for different answers, and what would the same memory do if it held old pictures
instead of springs? The paper's other half, ten Atari games, is not tested here.

**What came out**

- On the paper's test it works. After ten tasks in a row the network gets 95% right on
  average, against 78% when it is trained plainly. The paper reports 96.9%, from 25 times the
  training.
- The springs take 3.8 MB. The same 3.8 MB holds 487 old pictures of each task, and mixing
  those in does as well: 95%.
- On pictures of clothes, shuffled the same way, EWC loses 19 points between the second task
  and the tenth, and ends at 67%. The stored pictures end at 81%.
- With digits learned two at a time it fails. At the best of five strengths it ends at 32%
  right, where no springs at all give 20% and a hundred stored pictures of each task give 85%.

Two of these are known. That EWC fails when the tasks ask for different answers was shown by
[van de Ven and Tolias (2019)](https://arxiv.org/abs/1904.07734), and that a small store of old
examples does well by [Chaudhry et al. (2019)](https://arxiv.org/abs/1902.10486). The paper's
test on digits has been repeated before too, for one by
[Loke et al. (2025)](https://arxiv.org/abs/2507.10485).

Press **Run All**. The first run downloads 42 MB. The rest takes about ten minutes on four
cores.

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


def read_pictures(images, labels):
    """Each picture as a row of 28 x 28 = 784 pixels, and what it shows, 0 to 9."""
    return numbers(images, 16).reshape(-1, 784), numbers(labels, 8)


digits = {
    "train": read_pictures(digits_train, digits_train_labels),
    "test": read_pictures(digits_test, digits_test_labels),
}
clothes = {
    "train": read_pictures(clothes_train, clothes_train_labels),
    "test": read_pictures(clothes_test, clothes_test_labels),
}
pd.DataFrame(
    [
        {"pictures": name, "to learn from": len(d["train"][1]), "to test on": len(d["test"][1])}
        for name, d in (("digits (MNIST)", digits), ("clothes (Fashion-MNIST)", clothes))
    ]
)
```

**Output**

| pictures | to learn from | to test on |
| --- | --- | --- |
| digits (MNIST) | 60000 | 10000 |
| clothes (Fashion-MNIST) | 60000 | 10000 |

## The method

Every weight of a trained network gets a spring that pulls it back to where it was. The
springs differ: a weight that moves the network's answers a lot gets a stiff one, and a weight
that hardly matters stays free for the next task. The paper calls this *elastic weight
consolidation* (EWC).

What makes a weight matter is the diagonal of the *Fisher information*: change the weight a
little, and how much do the network's answers change? After each task it takes one look at
some of that task's pictures. After that the pictures can go.

The network is small: two hidden layers of 400 units, as in the paper's first figure, trained
by plain gradient descent. The two cells below are all of it.

## A network, and which of its weights matter

<sub>**kind** python</sub>

```python
# @name A network, and which of its weights matter
from itertools import pairwise


def view(pictures, order):
    """These pictures as the network sees them, with the task's pixels in their order."""
    return pictures[:, order].astype("f4") / np.float32(255)


def outputs(layers, pictures, drop=None):
    """What every layer gives for these pictures; the last is the scores of the ten digits."""
    active = [pictures]
    if drop is not None:
        active = [pictures * (drop.random(pictures.shape, dtype="f4") > 0.2) / np.float32(0.8)]
    for depth, (weights, offsets) in enumerate(layers):
        given = active[-1] @ weights + offsets
        if depth < len(layers) - 1:
            np.maximum(given, 0, out=given)
            if drop is not None:
                given *= (drop.random(given.shape, dtype="f4") > 0.5) * np.float32(2)
        active.append(given)
    return active


def chances(scores):
    powers = np.exp(scores - scores.max(axis=1, keepdims=True))
    return powers / powers.sum(axis=1, keepdims=True)


def cut(values, sizes):
    """One long list of numbers, seen as the weights and offsets of each layer."""
    layers, start = [], 0
    for wide, high in pairwise(sizes):
        middle, end = start + wide * high, start + wide * high + high
        layers.append((values[start:middle].reshape(wide, high), values[middle:end]))
        start = end
    return layers


def backward(layers, active, miss, slopes):
    """The slope of the loss for each weight, from how far the last layer's answers miss."""
    for depth in range(len(layers) - 1, -1, -1):
        np.matmul(active[depth].T, miss, out=slopes[depth][0])
        miss.sum(axis=0, out=slopes[depth][1])
        if depth:
            miss = (miss @ layers[depth][0].T) * (active[depth] > 0)


def importance(layers, pictures, sizes):
    """The diagonal of the Fisher information: how much each weight moves the answers.

    It is the square of each picture's own slope, averaged over the pictures and over the ten
    answers the network could give, each as often as the network gives it.
    """
    active = outputs(layers, pictures)
    said = chances(active[-1])
    fisher = np.zeros(sum(w.size + o.size for w, o in layers), "f4")
    parts = cut(fisher, sizes)
    for digit in range(said.shape[1]):
        miss = said.copy()
        miss[:, digit] -= 1
        for depth in range(len(layers) - 1, -1, -1):
            squares = said[:, [digit]] * miss**2
            parts[depth][0][:] += (active[depth] ** 2).T @ squares
            parts[depth][1][:] += squares.sum(axis=0)
            if depth:
                miss = (miss @ layers[depth][0].T) * (active[depth] > 0)
    return fisher / len(pictures)
```

## Learn one task after another

<sub>**kind** python</sub>

```python
# @name Learn one task after another
from itertools import pairwise

BATCH = 128
PASSES = 4  # over the pictures of each task
SIZES = (784, 400, 400, 10)  # pixels, two layers, and the ten digits


def score(layers, task):
    """The share of the task's test pictures the network gets right, in %."""
    said = outputs(layers, view(task["test"][0], task["order"]))[-1].argmax(axis=1)
    return 100 * np.mean(said == task["test"][1])


def learn(tasks, rate, *, keep=None, strength=0, epochs=PASSES, sizes=SIZES, looks=0, seed=0):
    """Train one network on each task in turn, and test it on every task so far.

    It is tested after each task, or `looks` times in every pass over the pictures.

    keep is what guards the old tasks: None, "dropout", "equal" (L2: a spring on every
    weight), "important" (EWC: springs as stiff as each weight matters), or a number of
    pictures of each old task to store and mix in.
    """
    if (keep in ("equal", "important")) != (strength > 0):
        raise ValueError("springs need a strength above 0, and nothing else takes one")
    if not (isinstance(keep, int) or keep in (None, "dropout", "equal", "important")):
        raise ValueError(f"no such way to guard the old tasks: {keep!r}")
    rng = np.random.default_rng(seed)
    values = np.concatenate(
        [
            part
            for wide, high in pairwise(sizes)
            for part in (rng.normal(0, np.sqrt(2 / wide), wide * high), np.zeros(high))
        ]
    ).astype("f4")
    slope = np.zeros_like(values)
    layers, slopes = cut(values, sizes), cut(slope, sizes)
    # The springs of all old tasks add up to one: how stiff, and stiffness times where it rests.
    stiff, rest = np.zeros_like(values), np.zeros_like(values)
    stored, history = [], []

    for number, task in enumerate(tasks):
        pictures, labels = task["train"]
        pull = np.float32(rate * strength) * rest
        hold = 1 / (1 + np.float32(rate * strength) * stiff)
        for epoch in range(epochs):
            count = max(1, len(pictures) // BATCH)
            batches = np.array_split(rng.permutation(len(pictures)), count)
            for step, rows in enumerate(batches, start=1):
                x, y = view(pictures[rows], task["order"]), labels[rows]
                if stored:
                    # As many stored pictures as new ones, drawn from all the old tasks.
                    draw = rng.integers(len(stored[0]), size=len(rows))
                    x, y = np.concatenate([x, stored[0][draw]]), np.append(y, stored[1][draw])
                active = outputs(layers, x, rng if keep == "dropout" else None)
                miss = chances(active[-1])
                miss[np.arange(len(y)), y] -= 1
                backward(layers, active, miss / len(y), slopes)
                values -= np.float32(rate) * slope
                if strength and number:
                    values += pull
                    values *= hold
                if looks:
                    test_now = step % max(1, count // looks) == 0
                else:
                    test_now = epoch == epochs - 1 and step == len(batches)
                if test_now:
                    history += [
                        (number + 1, number * epochs + epoch + step / len(batches), old + 1, s)
                        for old, s in enumerate(score(layers, t) for t in tasks[: number + 1])
                    ]
        wanted = max(2000, keep) if isinstance(keep, int) else 2000
        some = rng.choice(len(pictures), min(wanted, len(pictures)), replace=False)
        if keep == "equal":
            weight = np.ones_like(values)
        elif keep == "important":
            weight = importance(layers, view(pictures[some], task["order"]), sizes)
        else:
            weight = 0
        stiff += weight
        rest += weight * values
        if isinstance(keep, int):
            new = view(pictures[some[:keep]], task["order"]), labels[some[:keep]]
            stored = [np.concatenate(p) for p in zip(stored, new, strict=True)] if stored else new
    return pd.DataFrame(history, columns=["learned", "epoch", "task", "right"]), layers
```

## Make the tasks

<sub>**kind** python</sub>

```python
# @name Make the tasks
import os
from concurrent.futures import ThreadPoolExecutor

from threadpoolctl import threadpool_limits


def shuffled(pictures, count, side=28, seed=0):
    """Tasks that are the same pictures, each with a middle square of pixels in its own order."""
    edge = (28 - side) // 2
    square = np.arange(784).reshape(28, 28)[edge : 28 - edge, edge : 28 - edge].ravel()
    tasks = []
    for number in range(count):
        order = np.arange(784)
        order[square] = np.random.default_rng([seed, number]).permutation(square)
        tasks.append({"order": order, **pictures})
    return tasks


def two_at_a_time(pictures):
    """Five tasks: 0 or 1, 2 or 3, and so on. The network always picks among all ten."""
    pairs = []
    for low in range(0, 10, 2):
        parts = {}
        for part, (images, labels) in pictures.items():
            wanted = labels // 2 == low // 2
            parts[part] = images[wanted], labels[wanted]
        pairs.append({"order": np.arange(784), **parts})
    return pairs


def side_by_side(work, jobs):
    """Do the jobs at once, one core each."""
    with threadpool_limits(1), ThreadPoolExecutor(os.cpu_count()) as pool:
        return list(pool.map(work, jobs))
```

## Three tasks

The paper's tasks are handwritten digits with their pixels shuffled. Each task uses its own
shuffle, so each is as hard as the first, and what the network learned to see in one is no
help in the next. It learns task A, then B, then C, and never sees an old task again.

It is trained in three ways: with nothing to guard the old tasks, with an equal spring on every
weight (the paper calls this L2), and with EWC. The strength of the springs is a choice, so
both kinds get several. The paper gives neither its strengths nor its batch size.

Each way of training also gets the learning rate that suited it best in short trials: 0.5 for
EWC, 0.1 for the others. The trials, here and below, were scored on the test pictures, which
flatters every way a little. The learning rate is not what separates them. At 0.1, EWC still ends
with all three tasks at 96% or more, and equal springs did no better at 0.05, 0.2 or 0.5. Every
network is trained once, so a few tenths of a point mean nothing.

## What the paper's figure shows

<sub>**kind** python</sub>

```python
# @name What the paper's figure shows
# Read from the paper's own drawing of its figure 3, which keeps every point as a number.
# Panel A: % right on tasks A, B and C at the end of each training, for three methods.
PAPER_THREE = pd.DataFrame(
    [
        ("plain", "A", 97.3, 92.6, 87.0),
        ("plain", "B", None, 97.5, 93.4),
        ("plain", "C", None, None, 97.3),
        ("equal springs", "A", 97.7, 95.8, 96.0),
        ("equal springs", "B", None, 92.1, None),  # after C it is below what the figure shows
        ("equal springs", "C", None, None, 89.7),
        ("EWC", "A", 97.5, 97.5, 97.4),
        ("EWC", "B", None, 96.6, 96.5),
        ("EWC", "C", None, None, 95.1),
    ],
    columns=["method", "task", "after A", "after B", "after C"],
)
# Panel B: % right, averaged over the tasks so far, after two to ten of them.
PAPER_TEN = pd.DataFrame(
    {
        "EWC": [98.3, 98.2, 98.1, 97.9, 97.8, 97.6, 97.5, 97.1, 96.9],
        "dropout": [97.1, 95.4, 93.5, 91.0, 89.6, 87.8, 82.3, 82.2, 78.3],
    },
    index=pd.RangeIndex(2, 11, name="tasks"),
)
PAPER_SINGLE = 98.4
# Panel C: how far two tasks lean on the same weights, layer by layer.
PAPER_OVERLAP = pd.DataFrame(
    {
        "8 x 8": [0.79, 0.78, 0.83, 0.86, 0.88, 0.90],
        "26 x 26": [0.30, 0.53, 0.71, 0.79, 0.86, 0.89],
    },
    index=pd.RangeIndex(1, 7, name="layer"),
)
PAPER_THREE
```

**Output**

| method | task | after A | after B | after C |
| --- | --- | --- | --- | --- |
| plain | A | 97.3 | 92.6 | 87 |
| plain | B |  | 97.5 | 93.4 |
| plain | C |  |  | 97.3 |
| equal springs | A | 97.7 | 95.8 | 96 |
| equal springs | B |  | 92.1 |  |
| equal springs | C |  |  | 89.7 |
| EWC | A | 97.5 | 97.5 | 97.4 |
| EWC | B |  | 96.6 | 96.5 |
| EWC | C |  |  | 95.1 |

## Three tasks, guarded in three ways

<sub>**kind** python</sub>

```python
# @name Three tasks, guarded in three ways
# @timeout 3600
PLAIN = ("plain", 0.1, {})
SPRINGS = [
    ("equal springs", 0.1, {"keep": "equal", "strength": s}) for s in (1e-4, 1e-3, 1e-2, 1e-1)
]
EWC = [("EWC", 0.5, {"keep": "important", "strength": s}) for s in (1, 10, 30, 100, 1000)]


def three_tasks(job):
    method, rate, how = job
    history, _ = learn(shuffled(digits, 3), rate, looks=2, **how)
    return history.assign(method=method, strength=how.get("strength", 0))


three = pd.concat(side_by_side(three_tasks, [PLAIN, *SPRINGS, *EWC]), ignore_index=True)
three_ends = (
    three[three["epoch"] == PASSES * three["learned"]]
    .assign(task=lambda t: t["task"].map({1: "A", 2: "B", 3: "C"}))
    .pivot(index=["method", "strength", "task"], columns="learned", values="right")
    .set_axis(["after A", "after B", "after C"], axis=1)
    .reset_index()
)
three_ends.round({c: 1 for c in three_ends if c.startswith("after")})
```

**Output**

| method | strength | task | after A | after B | after C |
| --- | --- | --- | --- | --- | --- |
| EWC | 1 | A | 97.7 | 62.1 | 63.6 |
| EWC | 1 | B |  | 97.5 | 93.4 |
| EWC | 1 | C |  |  | 97.4 |
| EWC | 10 | A | 97.7 | 86.8 | 93.9 |
| EWC | 10 | B |  | 97.2 | 96.8 |
| EWC | 10 | C |  |  | 97 |
| EWC | 30 | A | 97.7 | 94.9 | 95.9 |
| EWC | 30 | B |  | 97.3 | 97.1 |
| EWC | 30 | C |  |  | 96.8 |
| EWC | 100 | A | 97.7 | 97.1 | 97.3 |
| EWC | 100 | B |  | 97.3 | 97.2 |
| EWC | 100 | C |  |  | 96.8 |
| EWC | 1000 | A | 97.7 | 97.7 | 97.6 |
| EWC | 1000 | B |  | 97.1 | 97.1 |
| EWC | 1000 | C |  |  | 96.3 |
| equal springs | 0.0001 | A | 96.9 | 94.2 | 90.1 |
| equal springs | 0.0001 | B |  | 97.1 | 95.6 |
| equal springs | 0.0001 | C |  |  | 97.3 |
| equal springs | 0.001 | A | 96.9 | 94.8 | 93.3 |
| equal springs | 0.001 | B |  | 97 | 95 |

*…showing 20 of 30 rows*

## Figure 3A: the first task, as two more are learned

<sub>**kind** python</sub>

```python
# @name Figure 3A: the first task, as two more are learned
import matplotlib.pyplot as plt

plt.style.use("strata")
# The strengths that come closest to the paper's drawing.
STRENGTH = {"plain": 0, "equal springs": 0.1, "EWC": 100}
COLORS = {"EWC": "C1", "equal springs": "C2", "plain": "C0"}


def draw_three(three):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for number, (ax, name) in enumerate(zip(axes, "ABC", strict=True), start=1):
        for method, color in COLORS.items():
            wanted = (three["method"] == method) & (three["strength"] == STRENGTH[method])
            line = three[wanted & (three["task"] == number)]
            ax.plot(line["epoch"], line["right"], color=color, label=method)
        for end in (PASSES, 2 * PASSES):
            ax.axvline(end, color="0.7", lw=1, ls="--")
        ax.set_xlim(0, 3 * PASSES)
        ax.set_ylim(75, 100)
        middles = [PASSES * (n + 0.5) for n in range(3)]
        ax.set_xticks(middles, ["learning A", "learning B", "learning C"])
        ax.set_title(f"Task {name}: test pictures right, %")
    axes[0].legend(loc="lower left")
    fig.tight_layout()
    return fig


draw_three(three)
```

![cell output](results/1.png)

## Keep the old, or learn the new

<sub>**kind** python</sub>

```python
# @name Keep the old, or learn the new
# After all three tasks, with springs of every strength: how much of A is left, and how well
# B and C were learned. The top right corner is where nothing is lost.
import matplotlib.pyplot as plt

plt.style.use("strata")


def draw_tradeoff(ends):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    wide = ends.pivot(index=["method", "strength"], columns="task", values="after C")
    for method, marks in wide.groupby("method", sort=False):
        marks = marks.droplevel("method").sort_index()
        new = marks[["B", "C"]].min(axis=1)
        ax.plot(marks["A"], new, "o-", color=COLORS[method], label=method, lw=1)
        for strength, a, b in zip(marks.index, marks["A"], new, strict=True):
            if method != "plain":
                # EWC's labels go above the line, but 1000 is right beside 100.
                above = method == "EWC" and strength != 1000
                ax.annotate(
                    f"{strength:g}",
                    (a, b),
                    xytext=(0, 7) if above else (0, -14),
                    textcoords="offset points",
                    ha="center",
                )
    ax.margins(x=0.08, y=0.08)
    ax.set_xlabel("task A right after learning all three, %")
    ax.set_title("The worse of tasks B and C, % right (numbers: strength of the springs)")
    ax.legend(loc="lower left")
    fig.tight_layout()
    return fig


draw_tradeoff(three_ends)
```

![cell output](results/2.png)

## Ten tasks

Can it go on? The paper goes to ten tasks, against training with *dropout*, which had come
out best before ([Goodfellow et al., 2013](https://arxiv.org/abs/1312.6211)).

Two things differ here. The paper trains 100 passes over the pictures for every task, on
networks of up to 2,000 units a layer, and picks the best of 50 settings. Here it is 4 passes
with 400 units, and settings from short trials: learning rates from 0.02 to 0.5 for each
method, and strengths of 1 to 300 for EWC.

## Ten tasks in a row

<sub>**kind** python</sub>

```python
# @name Ten tasks in a row
# @timeout 7200
from itertools import pairwise

MANY = 10
# What two numbers for each weight take up, in bytes, and how many pictures of each task fit in
# that. A pixel is one byte, and so is the label.
PICTURE_BYTES = 784 + 1
SPRING_BYTES = 2 * 4 * sum(wide * high + high for wide, high in pairwise(SIZES))
SAME_MEMORY = SPRING_BYTES // PICTURE_BYTES // MANY
SPRINGS_30 = {"keep": "important", "strength": 30}
TEN = [
    ("digits", "EWC", 0.5, SPRINGS_30),
    ("digits", "EWC", 0.1, SPRINGS_30),
    ("digits", "plain", 0.1, {}),
    ("digits", "plain", 0.5, {}),
    ("digits", "dropout", 0.1, {"keep": "dropout"}),
    ("digits", "100 stored", 0.2, {"keep": 100}),
    ("digits", "same memory stored", 0.2, {"keep": SAME_MEMORY}),
    ("digits", "2,000 stored", 0.2, {"keep": 2000}),
    ("clothes", "EWC", 0.2, SPRINGS_30),
    ("clothes", "plain", 0.1, {}),
    ("clothes", "same memory stored", 0.2, {"keep": SAME_MEMORY}),
]


def ten_tasks(job):
    pictures, method, rate, how = job
    tasks = shuffled({"digits": digits, "clothes": clothes}[pictures], MANY)
    # At the higher rate, plain training blows up. The table shows it, so no warning is needed.
    with np.errstate(over="ignore", invalid="ignore"):
        history, _ = learn(tasks, rate, **how)
    return history.assign(pictures=pictures, method=method, rate=rate)


ten = pd.concat(side_by_side(ten_tasks, TEN), ignore_index=True)
# After each task: how many of the test pictures of all the tasks so far are right.
growth = (
    ten.groupby(["pictures", "method", "rate", "learned"])["right"]
    .mean()
    .unstack()
    .loc[[(p, m, r) for p, m, r, _ in TEN]]
)
growth.columns = [f"{n} tasks" if n > 1 else "1 task" for n in growth.columns]
growth.round(1).reset_index()
```

**Output**

| pictures | method | rate | 1 task | 2 tasks | 3 tasks | 4 tasks | 5 tasks | 6 tasks | 7 tasks | 8 tasks | 9 tasks | 10 tasks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| digits | EWC | 0.5 | 97.7 | 96.1 | 96.6 | 96.8 | 96.7 | 96.7 | 96.4 | 96.4 | 96.1 | 95.2 |
| digits | EWC | 0.1 | 96.9 | 96.7 | 96.4 | 96.1 | 94.7 | 94.7 | 92.8 | 91.2 | 90 | 86.9 |
| digits | plain | 0.1 | 96.9 | 95.7 | 94.3 | 92.4 | 89.2 | 89.1 | 84.5 | 82.5 | 79.3 | 78.1 |
| digits | plain | 0.5 | 97.7 | 74.1 | 9.8 | 9.8 | 9.8 | 9.8 | 9.8 | 9.8 | 9.8 | 9.8 |
| digits | dropout | 0.1 | 93.9 | 93 | 92.2 | 91.2 | 88.5 | 84.3 | 79.1 | 79.1 | 77 | 72.5 |
| digits | 100 stored | 0.2 | 97.5 | 96.3 | 95.8 | 95.7 | 95.3 | 94.9 | 94.6 | 94.2 | 93.6 | 93.4 |
| digits | same memory stored | 0.2 | 97.5 | 96.8 | 96.7 | 96.3 | 96.1 | 96.1 | 95.9 | 95.8 | 95.5 | 95.4 |
| digits | 2,000 stored | 0.2 | 97.5 | 97.2 | 97.1 | 96.9 | 96.7 | 96.6 | 96.6 | 96.5 | 96.4 | 96.2 |
| clothes | EWC | 0.2 | 87 | 85.7 | 84.4 | 82.2 | 80.3 | 78.8 | 78.9 | 74.5 | 74.9 | 67.2 |
| clothes | plain | 0.1 | 86.2 | 83.7 | 72 | 67.1 | 60.5 | 59.7 | 57.8 | 54.2 | 51 | 54.8 |
| clothes | same memory stored | 0.2 | 87 | 85.2 | 84.9 | 83.2 | 83.5 | 83 | 82.3 | 81.7 | 81.6 | 80.8 |

## Ten tasks, against the paper

<sub>**kind** python</sub>

```python
# @name Ten tasks, against the paper
def after(method, tasks, pictures="digits"):
    """% right over the tasks so far, at the better of the learning rates tried."""
    column = "1 task" if tasks == 1 else f"{tasks} tasks"
    return (
        growth.sort_index().loc[(pictures, method)].sort_values(growth.columns[-1])[column].iloc[-1]
    )


COUNTS = [n for n in (2, 4, 6, 8, 10) if n <= MANY]
ten_table = pd.DataFrame(
    {
        "tasks": COUNTS,
        "EWC, paper": [PAPER_TEN["EWC"][n] for n in COUNTS],
        "EWC, here": [after("EWC", n) for n in COUNTS],
        "dropout, paper": [PAPER_TEN["dropout"][n] for n in COUNTS],
        "dropout, here": [after("dropout", n) for n in COUNTS],
        "plain, here": [after("plain", n) for n in COUNTS],
    }
)
ten_table.round(1)
```

**Output**

| tasks | EWC, paper | EWC, here | dropout, paper | dropout, here | plain, here |
| --- | --- | --- | --- | --- | --- |
| 2 | 98.3 | 96.1 | 97.1 | 93 | 95.7 |
| 4 | 98.1 | 96.8 | 93.5 | 91.2 | 92.4 |
| 6 | 97.8 | 96.7 | 89.6 | 84.3 | 89.1 |
| 8 | 97.5 | 96.4 | 82.3 | 79.1 | 82.5 |
| 10 | 96.9 | 95.2 | 78.3 | 72.5 | 78.1 |

## Figure 3B, and the same on clothes

<sub>**kind** python</sub>

```python
# @name Figure 3B, and the same on clothes
import matplotlib.pyplot as plt

plt.style.use("strata")


def draw_growth(growth):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    counts = np.arange(1, MANY + 1)
    lines = {"EWC": "C1", "same memory stored": "C3", "plain": "C0", "dropout": "C4"}
    for ax, pictures in ((left, "digits"), (right, "clothes")):
        for method, color in lines.items():
            if (pictures, method) in growth.index.droplevel("rate"):
                line = [after(method, n, pictures) for n in counts]
                ax.plot(counts, line, "o-", ms=4, color=color, label=method)
        ax.set_xticks(counts)
        ax.set_xlabel("tasks learned so far")
        ax.set_ylim(40, 100)
    left.plot(PAPER_TEN["EWC"], ":", color="C1", label="EWC, the paper")
    left.plot(PAPER_TEN["dropout"], ":", color="C4", label="dropout, the paper")
    left.set_title("Digits: % right, over the tasks so far")
    right.set_title("Clothes: % right, over the tasks so far")
    left.legend(loc="lower left")
    right.legend(loc="lower left")
    fig.tight_layout()
    return fig


draw_growth(growth)
```

![cell output](results/3.png)

## Or keep a few pictures

The paper sets aside the obvious cure, which is to store old pictures and mix them in. It calls
that impractical for many tasks, since the store grows with each one.

But EWC stores something too: two numbers for each weight, how stiff its spring is and where it
rests. How many pictures would fit in the same memory, and how well would they do?

That a small store of examples works well is known
([Chaudhry et al., 2019](https://arxiv.org/abs/1902.10486)). This only counts the bytes.

## What each way has to remember

<sub>**kind** python</sub>

```python
# @name What each way has to remember
memory = pd.DataFrame(
    [
        ("EWC", "two numbers for each weight", SPRING_BYTES, after("EWC", MANY)),
        *(
            (f"{kept:,} pictures of each task", "the pictures", MANY * kept * PICTURE_BYTES, right)
            for kept, right in (
                (100, after("100 stored", MANY)),
                (SAME_MEMORY, after("same memory stored", MANY)),
                (2000, after("2,000 stored", MANY)),
            )
        ),
    ],
    columns=["way", "keeps", "bytes", f"right after {MANY} tasks"],
)
memory.assign(megabytes=memory["bytes"] / 1e6).drop(columns="bytes").round(1)
```

**Output**

| way | keeps | right after 10 tasks | megabytes |
| --- | --- | --- | --- |
| EWC | two numbers for each weight | 95.2 | 3.8 |
| 100 pictures of each task | the pictures | 93.4 | 0.8 |
| 487 pictures of each task | the pictures | 95.4 | 3.8 |
| 2,000 pictures of each task | the pictures | 96.2 | 15.7 |

## Beyond the paper's test

Two changes to the test, one at a time.

**Clothes instead of digits.** [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)
has the same number of pictures, of the same size, and is harder. The ten tasks are shuffled
the same way. EWC gets the best of the learning rates 0.1 to 0.5 and the strengths 3, 30 and
300 from short trials.

**Digits two at a time.** Nothing is shuffled. The first task is to tell 0 from 1, the next 2
from 3, and so on, and at the end the network must name any of the ten. Each way is
run three times, because where EWC ends depends a lot on where it starts. Its springs go up to
100 million, past the strength that does best. That EWC fails here is known ([van de Ven and Tolias, 2019](https://arxiv.org/abs/1904.07734)).

## After ten tasks: which are left?

<sub>**kind** python</sub>

```python
# @name After ten tasks: which are left?
def left(pictures, method, learned=MANY):
    """% right on each task, once this many are learned, at the better of the rates tried."""
    rate = growth.sort_index().loc[(pictures, method)][growth.columns[-1]].idxmax()
    wanted = (ten["pictures"] == pictures) & (ten["method"] == method) & (ten["rate"] == rate)
    return ten[wanted & (ten["learned"] == learned)].set_index("task")["right"]


left_over = {}
for pictures, method in (
    ("digits", "EWC"),
    ("digits", "same memory stored"),
    ("clothes", "EWC"),
    ("clothes", "same memory stored"),
):
    left_over[f"{pictures}, {method}"] = left(pictures, method)
pd.DataFrame(left_over).round(1).reset_index()
```

**Output**

| task | digits, EWC | digits, same memory stored | clothes, EWC | clothes, same memory stored |
| --- | --- | --- | --- | --- |
| 1 | 96.4 | 93.9 | 85.1 | 79.8 |
| 2 | 96.7 | 93.4 | 80.2 | 79.3 |
| 3 | 95.5 | 94.4 | 76.3 | 78.7 |
| 4 | 96.2 | 95 | 70 | 80.3 |
| 5 | 95.1 | 95.1 | 63.3 | 79.8 |
| 6 | 94.5 | 95.9 | 67 | 80.3 |
| 7 | 94.2 | 96.1 | 37.2 | 79.6 |
| 8 | 94.9 | 96 | 64.3 | 81.9 |
| 9 | 94 | 96.8 | 48.8 | 82.4 |
| 10 | 94.6 | 97.4 | 79.8 | 86.1 |

## Digits learned two at a time

<sub>**kind** python</sub>

```python
# @name Digits learned two at a time
# @timeout 1800
PAIRS = [
    ("plain", 0.1, {}),
    ("EWC, strength 30", 0.1, {"keep": "important", "strength": 30}),
    *(
        (f"EWC, strength {strength:,}", 0.1, {"keep": "important", "strength": strength})
        for strength in (100_000, 1_000_000, 10_000_000, 100_000_000)
    ),
    ("100 stored", 0.1, {"keep": 100}),
]


def five_pairs(job):
    (method, rate, how), seed = job
    history, _ = learn(two_at_a_time(digits), rate, seed=seed, **how)
    return history.assign(method=method)


# The end differs a lot from one start to the next, so this is the average of three.
jobs = [(pair, seed) for pair in PAIRS for seed in range(3)]
pair_runs = pd.concat(side_by_side(five_pairs, jobs), ignore_index=True)
pairs = pair_runs[pair_runs["learned"] == 5].pivot_table(
    index="method", columns="task", values="right"
)
pairs.columns = [f"{2 * n - 2} or {2 * n - 1}" for n in pairs.columns]
pairs = pairs.loc[[name for name, *_ in PAIRS]]
pairs["average"] = pairs.mean(axis=1)
pairs.round(1).reset_index()
```

**Output**

| method | 0 or 1 | 2 or 3 | 4 or 5 | 6 or 7 | 8 or 9 | average |
| --- | --- | --- | --- | --- | --- | --- |
| plain | 0 | 0 | 0 | 0 | 98.8 | 19.8 |
| EWC, strength 30 | 0 | 0 | 0 | 0 | 98.7 | 19.7 |
| EWC, strength 100,000 | 0 | 0 | 1.7 | 12.6 | 77.9 | 18.5 |
| EWC, strength 1,000,000 | 1.8 | 0 | 34.3 | 63.6 | 19 | 23.7 |
| EWC, strength 10,000,000 | 25.5 | 26.6 | 96.2 | 10.7 | 0 | 31.8 |
| EWC, strength 100,000,000 | 17.4 | 50 | 46.1 | 0 | 0 | 22.7 |
| 100 stored | 91.7 | 74.6 | 76.4 | 86.7 | 97.5 | 85.4 |

## Do tasks share weights?

The paper's last question about digits: does EWC give each task its own weights, or do tasks
share them? It trains a deeper network on two tasks, and compares which weights matter for each.
1 means the two lean on the same weights, 0 on entirely different ones.

The tasks differ by a little, with only a square of 8 x 8 pixels in the middle shuffled, or by a
lot, with 26 x 26 of the 28 x 28.

## Do two tasks use the same weights?

<sub>**kind** python</sub>

```python
# @name Do two tasks use the same weights?
# @timeout 1800
DEEP = (784, 100, 100, 100, 100, 100, 100, 10)


def shared(job):
    """1 where two tasks lean on the same weights of a layer, 0 where on different ones."""
    side, seed = job
    both = shuffled(digits, 2, side=side, seed=seed)
    _, layers = learn(both, 0.1, keep="important", strength=30, epochs=8, sizes=DEEP)
    fishers = [
        cut(importance(layers, view(t["test"][0][:5000], t["order"]), DEEP), DEEP) for t in both
    ]
    rows = []
    for depth in range(6):
        roots = []
        for fisher in fishers:
            flat = np.concatenate([part.ravel() for part in fisher[depth]]).astype(float)
            roots.append(np.sqrt(flat / flat.sum()))
        rows.append((f"{side} x {side}", depth + 1, 1 - ((roots[0] - roots[1]) ** 2).sum() / 2))
    return rows


squares = [(side, seed) for side in (8, 26) for seed in range(2)]
overlap = (
    pd.DataFrame(
        [row for rows in side_by_side(shared, squares) for row in rows],
        columns=["square", "layer", "shared"],
    )
    .groupby(["layer", "square"])["shared"]
    .mean()
    .unstack()
)
overlap.join(PAPER_OVERLAP.add_prefix("paper, ")).round(2).reset_index()
```

**Output**

| layer | 26 x 26 | 8 x 8 | paper, 8 x 8 | paper, 26 x 26 |
| --- | --- | --- | --- | --- |
| 1 | 0.48 | 0.98 | 0.79 | 0.3 |
| 2 | 0.64 | 0.98 | 0.78 | 0.53 |
| 3 | 0.84 | 0.99 | 0.83 | 0.71 |
| 4 | 0.9 | 0.99 | 0.86 | 0.79 |
| 5 | 0.94 | 0.99 | 0.88 | 0.86 |
| 6 | 0.95 | 0.99 | 0.9 | 0.89 |

## The paper's sentences

Each verdict is the result of a comparison in the cell below, so it follows the numbers
upstream. "In part" means that some of what the sentence says came out, and some did not.

Not checked: the ten Atari games, which take 50 million frames each.

## What the paper says, checked

<sub>**kind** python</sub>

```python
# @name What the paper says, checked
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


# Three tasks: how far each is, at the end, below a network that has just learned only that.
CLOSE = 3  # points; the paper's own EWC is 2.2 short on task C
ends = three_ends.set_index(["method", "strength", "task"])
alone = ends.loc[("plain", 0, "C"), "after C"]
short = (alone - ends["after C"]).groupby(level=["method", "strength"]).max()
best_equal, best_ewc = short["equal springs"].idxmin(), short["EWC"].idxmin()
plain_a = ends.loc[("plain", 0, "A")]
ewc_ends = ends.xs(("EWC", best_ewc))["after C"]
equal_new = ends.xs(("equal springs", STRENGTH["equal springs"]))

# Ten tasks: how much the average falls from two tasks to ten.
fall = {m: after(m, 2) - after(m, 10) for m in ("EWC", "dropout")}
paper_fall = PAPER_TEN.loc[2] - PAPER_TEN.loc[10]
first, last = overlap.loc[1], overlap.loc[6]

claims = pd.DataFrame(
    [
        (
            "Trained plainly, task A falls from 97.3% to 92.6% after B, and to 87.0% after C",
            f"{plain_a['after A']:.1f}% to {plain_a['after B']:.1f}% and {plain_a['after C']:.1f}%",
            word(
                [
                    plain_a["after B"] < plain_a["after A"] - 1,
                    plain_a["after C"] < plain_a["after B"] - 1,
                    # At least half of what the paper sees it lose.
                    plain_a["after A"] - plain_a["after C"] > (97.3 - 87.0) / 2,
                ]
            ),
        ),
        (
            "Equal springs keep task A, but then B and C cannot be learned properly",
            f"with strong ones, B only gets to {equal_new.loc['B', 'after B']:.1f}% and "
            f"C to {equal_new.loc['C', 'after C']:.1f}%; at the best strength, the worst of the "
            f"three tasks ends {short['equal springs', best_equal]:.1f} points short",
            word([short["equal springs"].min() > CLOSE]),
        ),
        (
            "With EWC the network learns B and C well and does not forget A",
            ", ".join(f"{task} {right:.1f}%" for task, right in ewc_ends.items())
            + f", where one task alone gets {alone:.1f}%",
            word(ewc_ends > alone - CLOSE),
        ),
        (
            "With EWC, the average over ten tasks is 96.9%",
            f"{after('EWC', 10):.1f}%, within 2 points, with a 25th of the training",
            word([abs(after("EWC", 10) - PAPER_TEN["EWC"][10]) < 2]),
        ),
        (
            "EWC's errors grow only modestly: 1.4 points from two tasks to ten",
            f"{fall['EWC']:.1f} points",
            word([fall["EWC"] < 2 * paper_fall["EWC"]]),
        ),
        (
            "Dropout does not get there: it falls by 18.8 points",
            f"{fall['dropout']:.1f} points",
            word([fall["dropout"] > paper_fall["dropout"] / 2]),
        ),
        (
            "The more two tasks differ, the fewer weights they share near the input",
            f"in the first layer {first['8 x 8']:.2f} when they differ a little, "
            f"{first['26 x 26']:.2f} when they differ a lot",
            word([first["8 x 8"] - first["26 x 26"] > (0.79 - 0.30) / 2]),
        ),
        (
            "Near the output they share weights even then",
            f"in the last hidden layer {last['26 x 26']:.2f}, against {last['8 x 8']:.2f}",
            word(
                [last["8 x 8"] - last["26 x 26"] < 0.1, overlap["26 x 26"].is_monotonic_increasing]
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
| Trained plainly, task A falls from 97.3% to 92.6% after B, and to 87.0% after C | 96.9% to 94.2% and 89.8% | holds |
| Equal springs keep task A, but then B and C cannot be learned properly | with strong ones, B only gets to 88.8% and C to 82.3%; at the best strength, the worst of the three tasks ends 4.0 points short | holds |
| With EWC the network learns B and C well and does not forget A | A 97.3%, B 97.2%, C 96.8%, where one task alone gets 97.3% | holds |
| With EWC, the average over ten tasks is 96.9% | 95.2%, within 2 points, with a 25th of the training | holds |
| EWC's errors grow only modestly: 1.4 points from two tasks to ten | 0.9 points | holds |
| Dropout does not get there: it falls by 18.8 points | 20.6 points | holds |
| The more two tasks differ, the fewer weights they share near the input | in the first layer 0.98 when they differ a little, 0.48 when they differ a lot | holds |
| Near the output they share weights even then | in the last hidden layer 0.95, against 0.99 | holds |

## The main claims, tested

These are the claims the paper itself puts first, in its abstract and its two figures of
results. They were listed before this notebook was run, though after short trials that chose the
settings. The Atari games are half of the paper and are not tested here.

Each is tested on the paper's own setup where it can be, and then beyond it. The catalog's word
for how the paper held up comes from the first of the two, as [SCORING.md](https://github.com/bearing-research/papers/blob/main/SCORING.md) says.
A claim nobody tested does not count.

One rule changed after the results were known. Digits two at a time were first held to the
network's score at the end, which had to beat plain training by 10 points. They are now held to
the same rule as the ten tasks, how much the average falls. With the first rule, that row would
say "in part" beyond the paper's setup, not "does not hold". The word for the paper is the same.

## The main claims, tested

<sub>**kind** python</sub>

```python
# @name The main claims, tested
UNTESTED = ("", "not tested")
clothes_plain = [left("clothes", "plain", n)[1] for n in (1, 2, 3)]
clothes_alone = left("clothes", "EWC", 1)[1]
clothes_three = left("clothes", "EWC", 3)
clothes_fall = after("EWC", 2, "clothes") - after("EWC", 10, "clothes")
best_pairs = pairs[pairs.index.str.startswith("EWC")]["average"].idxmax()
pairs_so_far = pair_runs[pair_runs["method"] == best_pairs].groupby("learned")["right"].mean()
pairs_fall = pairs_so_far[2] - pairs_so_far[5]

MAIN = [
    (
        "Trained plainly on one task after another, a network forgets the old ones",
        "abstract; figure 3A",
        (claims["here"][0], claims["verdict"][0]),
        (
            "on clothes, " + " to ".join(f"{right:.1f}%" for right in clothes_plain),
            word(
                [
                    clothes_plain[1] < clothes_plain[0] - 1,
                    clothes_plain[2] < clothes_plain[1] - 1,
                    clothes_plain[0] - clothes_plain[2] > (97.3 - 87.0) / 2,
                ]
            ),
        ),
    ),
    (
        "A spring of the same strength on every weight does not solve it",
        "section 2.1; figure 3A",
        (
            f"at its best, the worst of three tasks ends {short['equal springs'].min():.1f} points "
            f"short; with EWC, {short['EWC'].min():.1f}",
            claims["verdict"][1],
        ),
        UNTESTED,
    ),
    (
        "With EWC, it learns the new tasks without forgetting the old",
        "abstract; figure 3A",
        (claims["here"][2], claims["verdict"][2]),
        (
            "on clothes, "
            + ", ".join(f"{right:.1f}%" for right in clothes_three)
            + f", where one task alone gets {clothes_alone:.1f}%",
            word(clothes_three > clothes_alone - CLOSE),
        ),
    ),
    (
        "It goes on for many tasks, with only modest growth in errors",
        "section 2.1; figure 3B",
        (
            f"from two tasks to ten, {fall['EWC']:.1f} points; dropout, {fall['dropout']:.1f}",
            word(
                [fall["EWC"] < 2 * paper_fall["EWC"], fall["dropout"] > paper_fall["dropout"] / 2]
            ),
        ),
        (
            f"on clothes, {clothes_fall:.1f} points; digits two at a time, {pairs_fall:.1f} points "
            f"from two tasks to five, ending at {pairs_so_far[5]:.1f}%",
            word([clothes_fall < 2 * paper_fall["EWC"], pairs_fall < 2 * paper_fall["EWC"]]),
        ),
    ),
    (
        "Unlike tasks use their own weights near the input, and share them near the output",
        "section 2.1; figure 3C",
        (
            f"shared: {first['26 x 26']:.2f} in the first layer, {last['26 x 26']:.2f} in the last",
            word(claims["verdict"][6:8] == "holds"),
        ),
        UNTESTED,
    ),
    ("One agent learns ten Atari games in sequence", "abstract; figure 4", UNTESTED, UNTESTED),
]
main_claims = pd.DataFrame(
    [(claim, where, *own, *beyond) for claim, where, own, beyond in MAIN],
    columns=["main claim", "where", "on its own setup", "there", "beyond it", "beyond"],
)
main_claims
```

**Output**

| main claim | where | on its own setup | there | beyond it | beyond |
| --- | --- | --- | --- | --- | --- |
| Trained plainly on one task after another, a network forgets the old ones | abstract; figure 3A | 96.9% to 94.2% and 89.8% | holds | on clothes, 86.2% to 81.0% to 53.3% | holds |
| A spring of the same strength on every weight does not solve it | section 2.1; figure 3A | at its best, the worst of three tasks ends 4.0 points short; with EWC, 0.5 | holds |  | not tested |
| With EWC, it learns the new tasks without forgetting the old | abstract; figure 3A | A 97.3%, B 97.2%, C 96.8%, where one task alone gets 97.3% | holds | on clothes, 86.2%, 83.4%, 83.5%, where one task alone gets 87.0% | in part |
| It goes on for many tasks, with only modest growth in errors | section 2.1; figure 3B | from two tasks to ten, 0.9 points; dropout, 20.6 | holds | on clothes, 18.6 points; digits two at a time, 33.2 points from two tasks to five, ending at 31.8% | does not hold |
| Unlike tasks use their own weights near the input, and share them near the output | section 2.1; figure 3C | shared: 0.48 in the first layer, 0.95 in the last | holds |  | not tested |
| One agent learns ten Atari games in sequence | abstract; figure 4 |  | not tested |  | not tested |

## Use it

- **Your own tasks.** `learn` takes a list of tasks. Each holds pictures to learn from and to
  test on, as rows of pixels with a label from 0 to 9, and the order to read the pixels in.
- **Another guard.** `learn` has one place where a task ends and its springs are set. Replace
  `importance` there with your own measure of what matters.
- **Longer training, wider networks, more tasks.** Change `PASSES` and `SIZES` above `learn`,
  and `MANY` above `ten_tasks`. The table of the paper's sentences needs at least ten tasks.
- **Cite the paper** for the ideas: Kirkpatrick et al., *Overcoming catastrophic forgetting in
  neural networks*, PNAS 114 (13), 2017. Cite this notebook for the check.

*Data: MNIST, by LeCun, Cortes and Burges, from the copy PyTorch uses;
[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), by Xiao, Rasul and
Vollgraf (2017, MIT license).*
