# Understanding deep learning requires rethinking generalization, rebuilt

Chiyuan Zhang, Samy Bengio, Moritz Hardt, Benjamin Recht and Oriol Vinyals, ICLR 2017
([paper](https://arxiv.org/abs/1611.03530)).

A neural network has more numbers to set than examples to learn from, so it could simply remember
every example. The usual explanation was that something stops it. This paper gave networks photos
with random labels, where remembering is all there is to do, and they got every one right. So
whatever makes networks work on new pictures, it is not that they cannot memorize.

This notebook rebuilds that test for the paper's two plain networks, and its test of a much older
method that behaves the same way, in NumPy and SciPy. Then it asks what the paper did not: what
happens when some of the labels are wrong, as in real data? The paper's convolutional networks
and ImageNet are not tested here.

**What came out**

- The networks do memorize. They fit random labels on 50,000 photos to 99.0% and 99.9%, and are
  then right on 9 to 10% of new ones, which is chance. With the right labels they get 51% and 53%.
  All of it is within 1.5 points of the paper.
- Random labels take 2.2 times as long to fit as the right ones. The paper has 2 times.
- The older method, a kernel that fits all 60,000 digits exactly, gets 1.22% of new ones wrong.
  The paper has 1.2%.
- With right labels, holding the methods back gains little. For a kernel that learns from 8,000
  pictures it is nothing on digits, as the paper says, and 0.7 points on photos. For the network,
  stopping at the best moment gains 0.3.
- With 40% of the labels made random it matters a lot. The error of the same kernel on digits
  halves, from 10.7% to 5.4%. The network is best after 2 of its 47 passes, with 42% right, and
  ends at 32%.

That networks learn simple patterns first and remember the rest later was shown by
[Arpit et al. (2017)](https://arxiv.org/abs/1706.05394).

Press **Run All**. The first run downloads 155 MB. The rest takes about twenty minutes on four
cores, and 10 GB of memory.

## Read the photos and the digits

<sub>**kind** python</sub>

```python
# @name Read the photos and the digits
# @fetch photos_train https://huggingface.co/datasets/uoft-cs/cifar10/resolve/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text/train-00000-of-00001.parquet
# @fetch photos_test https://huggingface.co/datasets/uoft-cs/cifar10/resolve/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text/test-00000-of-00001.parquet
# @fetch digits_train https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz
# @fetch digits_train_labels https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz
# @fetch digits_test https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz
# @fetch digits_test_labels https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz
import gzip
import io

import numpy as np
import pandas as pd
from PIL import Image


def read_photos(path):
    """Each photo's middle 28 x 28 pixels, in 3 colors, as one row, and what it shows, 0 to 9."""
    table = pd.read_parquet(path)
    photos = np.stack([np.asarray(Image.open(io.BytesIO(p["bytes"]))) for p in table["img"]])
    return photos[:, 2:30, 2:30].reshape(len(photos), -1), table["label"].to_numpy()


def numbers(path, header):
    return np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8, offset=header)


def read_digits(images, labels):
    return numbers(images, 16).reshape(-1, 784), numbers(labels, 8).astype(int)


photos = {"train": read_photos(photos_train), "test": read_photos(photos_test)}
digits = {
    "train": read_digits(digits_train, digits_train_labels),
    "test": read_digits(digits_test, digits_test_labels),
}
pd.DataFrame(
    [
        {
            "pictures": name,
            "to learn from": len(d["train"][1]),
            "to test on": len(d["test"][1]),
            "numbers in each": d["train"][0].shape[1],
        }
        for name, d in (("photos (CIFAR-10)", photos), ("digits (MNIST)", digits))
    ]
)
```

**Output**

| pictures | to learn from | to test on | numbers in each |
| --- | --- | --- | --- |
| photos (CIFAR-10) | 50000 | 10000 | 2352 |
| digits (MNIST) | 60000 | 10000 | 784 |

## Labels that mean nothing

Take 50,000 photos of airplanes, cats, trucks and seven other things. Throw the labels away, and
give each photo a new one at random. Nothing is left to learn. A network can still get every
training photo right, but only by remembering them one by one.

The paper trains Inception, AlexNet and two plain networks this way. This notebook has the two
plain ones: one layer of 512 units, and three of them. The recipe is the paper's: each photo's
middle 28 x 28 pixels, gradient descent with a momentum of 0.9, and a rate that starts at 0.01 and
shrinks by 5% with each pass. The paper does not give its batch size or its weight decay. Here
they are 128 and 0.0005.

Training stops when 99% of the photos are right for the small network (the paper's own gets to
99.3% on random labels) and 99.9% for the large one, or after 70 passes. Each is trained once.

## A network, and how it learns

<sub>**kind** python</sub>

```python
# @name A network, and how it learns
BATCH = 128
MOST = 70  # passes over the pictures, at most


def whitened(pictures):
    """Each picture on its own, moved to a mean of 0 and a spread of 1, as in the paper."""
    values = pictures.astype("f4") / np.float32(255)
    values -= values.mean(axis=1, keepdims=True)
    floor = np.float32(pictures.shape[1] ** -0.5)
    return values / np.maximum(values.std(axis=1, keepdims=True), floor)


def outputs(layers, x):
    """What every layer gives; the last is the scores of the ten classes."""
    active = [x]
    for depth, (weights, offsets) in enumerate(layers):
        given = active[-1] @ weights + offsets
        active.append(np.maximum(given, 0) if depth < len(layers) - 1 else given)
    return active


def right(layers, x, y):
    """The share the network gets right, in %."""
    said = [outputs(layers, x[i : i + 5000])[-1].argmax(axis=1) for i in range(0, len(x), 5000)]
    return 100 * np.mean(np.concatenate(said) == y)


def learn(train, test, hidden, *, decay=0.0, until=99.0, seed=0):
    """Gradient descent, by the paper's recipe, until this % of the training pictures is right.

    The rate starts at 0.01 and shrinks by 5% after every pass, with a momentum of 0.9. decay is
    how hard every step pulls the weights toward zero. The result has a row for each pass, with
    how much the network gets right after it. In training that is on 10,000 pictures, or on all of
    them once it may be done.
    """
    (x, y), rng = train, np.random.default_rng(seed)
    sizes = [x.shape[1], *hidden, 10]
    layers = [
        (rng.normal(0, np.sqrt(2 / wide), (wide, high)).astype("f4"), np.zeros(high, "f4"))
        for wide, high in zip(sizes, sizes[1:], strict=False)
    ]
    speeds = [tuple(np.zeros_like(part) for part in layer) for layer in layers]
    history = []
    for step in range(MOST):
        rate, order = np.float32(0.01 * 0.95**step), rng.permutation(len(x))
        loss = 0
        for start in range(0, len(x) - BATCH + 1, BATCH):
            rows = order[start : start + BATCH]
            active, wanted = outputs(layers, x[rows]), (np.arange(BATCH), y[rows])
            scores = active[-1] - active[-1].max(axis=1, keepdims=True)
            miss = np.exp(scores)
            miss /= miss.sum(axis=1, keepdims=True)
            loss -= np.log(miss[wanted] + np.float32(1e-12)).sum()
            miss[wanted] -= 1
            miss /= np.float32(BATCH)
            for depth in range(len(layers) - 1, -1, -1):
                slopes = active[depth].T @ miss, miss.sum(axis=0)
                if depth:
                    miss = (miss @ layers[depth][0].T) * (active[depth] > 0)
                if decay:
                    slopes[0][:] += np.float32(decay) * layers[depth][0]
                for part, speed, slope in zip(layers[depth], speeds[depth], slopes, strict=True):
                    speed *= np.float32(0.9)
                    slope *= rate
                    speed -= slope
                    part += speed
        trained = right(layers, x[:10_000], y[:10_000])
        if trained > until - 0.5 or step == MOST - 1:
            trained = right(layers, x, y)
        history.append((step + 1, loss / len(x), trained, right(layers, *test)))
        if trained >= until:
            break
    return pd.DataFrame(history, columns=["pass", "loss", "train", "test"])
```

## Train them all

<sub>**kind** python</sub>

```python
# @name Train them all
# @timeout 7200
import os
from concurrent.futures import ThreadPoolExecutor

from threadpoolctl import threadpool_limits

SMALL, LARGE = "MLP 1x512", "MLP 3x512"
HIDDEN = {SMALL: (512,), LARGE: (512, 512, 512)}
# The paper's own small network stops at 99.3% on random labels.
UNTIL = {SMALL: 99.0, LARGE: 99.9}
DECAY = 5e-4
# Network, pictures, the share of labels made random, and weight decay.
RUNS = [
    *((net, "photos", wrong, decay) for net in HIDDEN for wrong in (0, 1) for decay in (0, DECAY)),
    *((SMALL, "photos", wrong, 0) for wrong in (0.2, 0.4, 0.6, 0.8)),
    *((SMALL, pictures, 0, 0) for pictures in ("shuffled", "random pixels", "gaussian")),
]


def with_wrong(labels, share, rng):
    """These labels, with this share of them drawn again, evenly from the ten."""
    return np.where(rng.random(len(labels)) < share, rng.integers(10, size=len(labels)), labels)


def changed(kind, x, rng):
    if kind == "shuffled":  # the same new order for every picture
        return x[:, np.random.default_rng(1).permutation(x.shape[1])]
    if kind == "random pixels":  # another order for each
        return rng.permuted(x, axis=1)
    if kind == "gaussian":  # nothing of the picture is left
        return rng.standard_normal(x.shape, dtype="f4")
    return x


def one_network(run):
    net, kind, wrong, decay = run
    rng = np.random.default_rng(2)
    train, test = ((changed(kind, x, rng), y) for x, y in (seen, unseen))
    train = train[0], with_wrong(train[1], wrong, rng)
    history = learn(train, test, HIDDEN[net], decay=decay, until=UNTIL[net])
    return history.assign(network=net, pictures=kind, wrong=wrong, decay=decay)


seen, unseen = ((whitened(x), y) for x, y in (photos["train"], photos["test"]))
with threadpool_limits(1), ThreadPoolExecutor(os.cpu_count()) as pool:
    networks = pd.concat(pool.map(one_network, RUNS), ignore_index=True)
ends = networks.groupby(["network", "pictures", "wrong", "decay"], sort=False).last()
ends.round({"loss": 2, "train": 2, "test": 2}).reset_index()
```

**Output**

| network | pictures | wrong | decay | pass | loss | train | test |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MLP 1x512 | photos | 0 | 0 | 25 | 0.11 | 99.14 | 50.99 |
| MLP 1x512 | photos | 0 | 0.0005 | 27 | 0.13 | 99.05 | 51.13 |
| MLP 1x512 | photos | 1 | 0 | 69 | 0.16 | 99.02 | 9.23 |
| MLP 1x512 | photos | 1 | 0.0005 | 70 | 0.22 | 98.63 | 9.72 |
| MLP 3x512 | photos | 0 | 0 | 15 | 0.02 | 99.96 | 52.78 |
| MLP 3x512 | photos | 0 | 0.0005 | 15 | 0.05 | 99.9 | 52.83 |
| MLP 3x512 | photos | 1 | 0 | 26 | 0.03 | 99.92 | 10.43 |
| MLP 3x512 | photos | 1 | 0.0005 | 28 | 0.06 | 99.91 | 9.58 |
| MLP 1x512 | photos | 0.2 | 0 | 37 | 0.13 | 99.01 | 41.03 |
| MLP 1x512 | photos | 0.4 | 0 | 47 | 0.14 | 99.09 | 31.84 |
| MLP 1x512 | photos | 0.6 | 0 | 54 | 0.16 | 99.01 | 24.02 |
| MLP 1x512 | photos | 0.8 | 0 | 63 | 0.16 | 99.08 | 16.11 |
| MLP 1x512 | shuffled | 0 | 0 | 25 | 0.11 | 99.18 | 50.74 |
| MLP 1x512 | random pixels | 0 | 0 | 6 | 0.33 | 99.71 | 10.18 |
| MLP 1x512 | gaussian | 0 | 0 | 6 | 0.31 | 99.82 | 10.44 |

## What the paper has

<sub>**kind** python</sub>

```python
# @name What the paper has
# Its tables 1 and 4: % right in training and on new photos, for its two plain networks.
PAPER_TABLE = pd.DataFrame(
    [
        ("MLP 1x512", 0, "no", 100.0, 50.51),
        ("MLP 1x512", 0, "yes", 99.80, 50.39),
        ("MLP 1x512", 1, "no", 99.34, 10.61),
        ("MLP 1x512", 1, "yes", 99.21, None),
        ("MLP 3x512", 0, "no", 100.0, 52.39),
        ("MLP 3x512", 0, "yes", 100.0, 53.35),
        ("MLP 3x512", 1, "no", 100.0, 10.48),
        ("MLP 3x512", 1, "yes", 100.0, None),
    ],
    columns=["network", "wrong", "weight decay", "train", "test"],
).set_index(["network", "wrong", "weight decay"])
# Its figure 1, for MLP 1x512, read from the drawing, which keeps every point as a number.
PAPER_FIGURE = pd.DataFrame(
    {
        "times longer": [1, 1.29, 1.43, 1.57, 1.68, 1.78, 1.93, 1.93, 1.97, 2.00, 1.97],
        "test error": [49.5, 58.5, 65.7, 71.9, 75.8, 79.6, 86.6, 86.6, 88.4, 89.5, 89.9],
    },
    index=pd.Index([n / 10 for n in range(11)], name="wrong"),
)
PAPER_KERNEL = {"digits": 1.2, "photos": 46}  # table 3: % wrong on new pictures
PAPER_FIGURE.reset_index()
```

**Output**

| wrong | times longer | test error |
| --- | --- | --- |
| 0 | 1 | 49.5 |
| 0.1 | 1.29 | 58.5 |
| 0.2 | 1.43 | 65.7 |
| 0.3 | 1.57 | 71.9 |
| 0.4 | 1.68 | 75.8 |
| 0.5 | 1.78 | 79.6 |
| 0.6 | 1.93 | 86.6 |
| 0.7 | 1.93 | 86.6 |
| 0.8 | 1.97 | 88.4 |
| 0.9 | 2 | 89.5 |
| 1 | 1.97 | 89.9 |

## Table 1: right and random labels

<sub>**kind** python</sub>

```python
# @name Table 1: right and random labels
on_photos = ends.xs("photos", level="pictures").reset_index()
table_1 = (
    on_photos[on_photos["wrong"].isin([0, 1])]
    .assign(**{"weight decay": lambda t: np.where(t["decay"] > 0, "yes", "no")})
    .set_index(["network", "wrong", "weight decay"])[["train", "test"]]
    .join(PAPER_TABLE.add_prefix("paper, "))
)
shown = table_1.reset_index()
shown.insert(1, "labels", np.where(shown["wrong"] == 1, "random", "right"))
shown.drop(columns="wrong").round(2)
```

**Output**

| network | labels | weight decay | train | test | paper, train | paper, test |
| --- | --- | --- | --- | --- | --- | --- |
| MLP 1x512 | right | no | 99.14 | 50.99 | 100 | 50.51 |
| MLP 1x512 | right | yes | 99.05 | 51.13 | 99.8 | 50.39 |
| MLP 1x512 | random | no | 99.02 | 9.23 | 99.34 | 10.61 |
| MLP 1x512 | random | yes | 98.63 | 9.72 | 99.21 |  |
| MLP 3x512 | right | no | 99.96 | 52.78 | 100 | 52.39 |
| MLP 3x512 | right | yes | 99.9 | 52.83 | 100 | 53.35 |
| MLP 3x512 | random | no | 99.92 | 10.43 | 100 | 10.48 |
| MLP 3x512 | random | yes | 99.91 | 9.58 | 100 |  |

## Somewhere in between

What if only some of the labels are random? The paper's Figure 1 goes from none to all of them,
and also swaps the pictures for noise: with their pixels in another order, the same for all
or another for each, or with nothing of the picture left.

*Made random* means drawn again, so one in ten of those comes out right by luck. When 40% are made
random, 36% are wrong.

## More and more wrong labels

<sub>**kind** python</sub>

```python
# @name More and more wrong labels
FITTED = 98  # % right in training; a little below where the runs stop, so that all pass it


def passes_to(share, net=SMALL, pictures="photos"):
    """How many passes until the network has fitted its training pictures."""
    wanted = (networks["network"] == net) & (networks["pictures"] == pictures)
    run = networks[wanted & (networks["wrong"] == share) & (networks["decay"] == 0)]
    done = run.loc[run["train"] >= FITTED, "pass"]
    if done.empty:
        raise ValueError(f"{net} never fitted {pictures} with {share:.0%} of the labels random")
    return done.iloc[0]


one_layer = on_photos[(on_photos["network"] == SMALL) & (on_photos["decay"] == 0)].sort_values(
    "wrong"
)
growth = pd.DataFrame(
    {
        "wrong": one_layer["wrong"],
        "train": one_layer["train"],
        "test error": 100 - one_layer["test"],
        "passes": [passes_to(share) for share in one_layer["wrong"]],
    }
).set_index("wrong")
growth["times longer"] = growth["passes"] / growth["passes"][0]
growth.join(PAPER_FIGURE.add_prefix("paper, ")).round(2).reset_index().rename(
    columns={"wrong": "labels made random"}
)
```

**Output**

| labels made random | train | test error | passes | times longer | paper, times longer | paper, test error |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 99.14 | 49.01 | 23 | 1 | 1 | 49.5 |
| 0.2 | 99.01 | 58.97 | 34 | 1.48 | 1.43 | 65.7 |
| 0.4 | 99.09 | 68.16 | 39 | 1.7 | 1.68 | 75.8 |
| 0.6 | 99.01 | 75.98 | 45 | 1.96 | 1.93 | 86.6 |
| 0.8 | 99.08 | 83.89 | 47 | 2.04 | 1.97 | 88.4 |
| 1 | 99.02 | 90.77 | 51 | 2.22 | 1.97 | 89.9 |

## Figure 1, with the plain network

<sub>**kind** python</sub>

```python
# @name Figure 1, with the plain network
import matplotlib.pyplot as plt

plt.style.use("strata")


def draw_growth(networks, growth):
    fig, (left, middle, right_one) = plt.subplots(1, 3, figsize=(12, 3.8))
    runs = networks[(networks["network"] == SMALL) & (networks["decay"] == 0)]
    for label, pictures, wrong, color in (
        ("right labels", "photos", 0, "C0"),
        ("random labels", "photos", 1, "C1"),
        ("shuffled pixels", "shuffled", 0, "C2"),
        ("gaussian noise", "gaussian", 0, "C3"),
    ):
        run = runs[(runs["pictures"] == pictures) & (runs["wrong"] == wrong)]
        style = ":" if pictures == "shuffled" else "-"
        left.plot(run["pass"], run["loss"], style, color=color, label=label)
    left.set_title("Loss in training")
    left.set_xlabel("passes over the photos")
    left.set_ylim(0, 2.6)
    left.legend()
    for ax, column, title in (
        (middle, "times longer", "Times longer to fit"),
        (right_one, "test error", "New photos wrong, %"),
    ):
        ax.plot(growth[column], "o-", color="C0", label="here")
        ax.plot(PAPER_FIGURE[column], ":", color="C0", label="the paper")
        ax.set_title(title)
        ax.set_xlabel("share of labels made random")
        ax.legend(loc="lower right")
    middle.set_ylim(0, 3)
    right_one.set_ylim(0, 100)
    fig.tight_layout()
    return fig


draw_growth(networks, growth)
```

![cell output](results/1.png)

## It is not only networks

The paper then shows the same puzzle in something much simpler. Compare a new picture with every
training picture, and let the most similar ones count most. How much each one counts is set so that
every training label comes out exactly right. That is one table of numbers and one set of
equations: a *kernel* method, from long before deep learning.

It remembers everything, wrong labels too, and has nothing to hold it back. It should do badly,
and it does not.

The table for 60,000 digits takes 30 GB in the paper. Half of it is a mirror image, and shorter
numbers do, so here it takes 8 GB. The two cells below need about 10 GB of free memory.

## Fit every label exactly

<sub>**kind** python</sub>

```python
# @name Fit every label exactly
from scipy.linalg import cholesky, solve_triangular

TILE = 5000  # pictures at a time


def alike(a, b, width):
    """1 for the same picture, falling to 0 as two get further apart than the width."""
    apart = a @ b.T
    apart *= -2
    apart += (a * a).sum(axis=1)[:, None]
    apart += (b * b).sum(axis=1)
    apart /= -2 * np.float32(width) ** 2
    return np.exp(np.minimum(apart, 0, out=apart), out=apart)


def factor(x, width):
    """The table of how alike all pictures are, as a lower triangle times its mirror image.

    The table is symmetric, so half of it is kept, in tiles, and each is worked on in place.
    """
    parts = [x[i : i + TILE] for i in range(0, len(x), TILE)]
    count = len(parts)
    tiles = {(i, j): alike(parts[i], parts[j], width) for i in range(count) for j in range(i + 1)}
    for j in range(count):
        tiles[j, j] = cholesky(tiles[j, j], lower=True, overwrite_a=True)
        for i in range(j + 1, count):
            tiles[i, j] = solve_triangular(tiles[j, j], tiles[i, j].T, lower=True).T
        for i in range(j + 1, count):
            for k in range(j + 1, i + 1):
                tiles[i, k] -= tiles[i, j] @ tiles[k, j].T
    return tiles


def solve(tiles, wanted):
    """How much each picture counts, so that every training answer is the one wanted."""
    given = [wanted[i : i + TILE].astype("f4") for i in range(0, len(wanted), TILE)]
    count = len(given)
    for i in range(count):
        for j in range(i):
            given[i] -= tiles[i, j] @ given[j]
        given[i] = solve_triangular(tiles[i, i], given[i], lower=True)
    for i in reversed(range(count)):
        for j in range(i + 1, count):
            given[i] -= tiles[j, i].T @ given[j]
        given[i] = solve_triangular(tiles[i, i], given[i], lower=True, trans="T")
    return np.concatenate(given)


def answers(x, new, counts, width):
    """The class with the highest score, for each new picture."""
    return np.concatenate(
        [(alike(new[i : i + 1000], x, width) @ counts).argmax(1) for i in range(0, len(new), 1000)]
    )


def exact_fit(train, test, width):
    """% wrong on 10,000 of the training pictures and on new ones, with every label fitted."""
    x, y = train
    counts = solve(factor(x, width), np.eye(10)[y])
    some = x[:10_000], y[:10_000]
    return [100 * np.mean(answers(x, new, counts, width) != real) for new, real in (some, test)]
```

## Every label of 60,000 digits and 50,000 photos

<sub>**kind** python</sub>

```python
# @name Every label of 60,000 digits and 50,000 photos
# @timeout 7200
# The paper does not give its widths. These came out of trials on 8,000 and 20,000 pictures.
WIDTH = {"digits": 5.0, "photos": 5.0}


def ready(pictures):
    """The pictures as they are, each number from 0 to 1."""
    parts = {"digits": digits, "photos": photos}[pictures].values()
    return [(x.astype("f4") / np.float32(255), y) for x, y in parts]


exact = pd.DataFrame(
    [(name, *exact_fit(*ready(name), width)) for name, width in WIDTH.items()],
    columns=["pictures", "wrong in training, %", "wrong on new ones, %"],
)
exact.assign(**{"the paper, %": exact["pictures"].map(PAPER_KERNEL)}).round(2)
```

**Output**

| pictures | wrong in training, % | wrong on new ones, % | the paper, % |
| --- | --- | --- | --- |
| digits | 0 | 1.22 | 1.2 |
| photos | 0 | 43.21 | 46 |

## When some labels are wrong

The paper finds that regularization matters little: on digits the kernel does as well without
any, and the plain networks lose a point at most. Only on photos put through random filters does
it help the kernel, from 17% wrong to 15%. All of that is with the right labels. Real data has
mistakes in it.

So here both are tried with 40% of the labels made random. The kernel learns from 8,000 pictures,
not all of them, so that seven strengths can be tried. It gets *ridge* regularization, which lets
it miss a label when fitting it would cost too much. The network gets the simplest kind there
is: stop early.

The best strength, and the best moment to stop, are picked on the new pictures themselves, for
right and wrong labels alike. So the gains are the most that could be had.

That kernels which fit wrong labels exactly still do better than chance is known
([Belkin et al., 2018](https://arxiv.org/abs/1802.01396)), and so is that networks learn the simple
patterns first and remember the rest later
([Arpit et al., 2017](https://arxiv.org/abs/1706.05394)).

## Exact, or not quite

<sub>**kind** python</sub>

```python
# @name Exact, or not quite
# @timeout 3600
from scipy.linalg import eigh

FEW = 8000  # pictures to learn from, so that every strength can be tried
WIDTHS = {"digits": (3.0, 5.0), "photos": (5.0, 8.0)}
STRENGTHS = (0, 0.001, 0.01, 0.1, 1, 10, 100)


def by_strength(train, test, width):
    """% wrong on new pictures, for each strength of the regularization, right labels or not."""
    (x, y), (new, real) = train, test
    x, y = x[:FEW], y[:FEW]
    sizes, ways = eigh(alike(x, x, width).astype(float), overwrite_a=True)
    seen_new = alike(new, x, width).astype(float) @ ways
    rows = []
    for share in (0, 0.4):
        wanted = ways.T @ np.eye(10)[with_wrong(y, share, np.random.default_rng(3))]
        for strength in STRENGTHS:
            said = (seen_new @ (wanted / (sizes[:, None] + strength))).argmax(axis=1)
            rows.append((width, share, strength, 100 * np.mean(said != real)))
    return rows


strengths = pd.DataFrame(
    [
        (name, *row)
        for name, widths in WIDTHS.items()
        for width in widths
        for row in by_strength(*ready(name), width)
    ],
    columns=["pictures", "width", "wrong", "strength", "error"],
)
# Each line is at the width that does best with every label fitted exactly.
exactly = strengths[strengths["strength"] == 0]
chosen = exactly.loc[exactly.groupby(["pictures", "wrong"])["error"].idxmin()]
at_width = strengths.merge(chosen[["pictures", "wrong", "width"]])
regularized = pd.DataFrame(
    {
        "width": chosen.set_index(["pictures", "wrong"])["width"],
        "labels fitted exactly": chosen.set_index(["pictures", "wrong"])["error"],
        "best strength": at_width.groupby(["pictures", "wrong"])["error"].min(),
    }
)
regularized.round(2).reset_index().rename(columns={"wrong": "labels made random"})
```

**Output**

| pictures | labels made random | width | labels fitted exactly | best strength |
| --- | --- | --- | --- | --- |
| digits | 0 | 5 | 2.9 | 2.9 |
| digits | 0.4 | 3 | 10.67 | 5.38 |
| photos | 0 | 5 | 54.53 | 53.84 |
| photos | 0.4 | 5 | 63.71 | 58.96 |

## Stop early, or go on to the end

<sub>**kind** python</sub>

```python
# @name Stop early, or go on to the end
def at_best(share):
    """% right on new photos at the end, and at the best pass on the way there."""
    wanted = (networks["network"] == SMALL) & (networks["pictures"] == "photos")
    run = networks[wanted & (networks["wrong"] == share) & (networks["decay"] == 0)]
    top = run.loc[run["test"].idxmax()]
    return share, run["test"].iloc[-1], top["test"], top["pass"], top["train"]


stopping = pd.DataFrame(
    [at_best(share) for share in (0, 0.2, 0.4, 0.6, 0.8)],
    columns=["labels made random", "at the end", "at best", "best pass", "training right by then"],
)
stopping.round(1)
```

**Output**

| labels made random | at the end | at best | best pass | training right by then |
| --- | --- | --- | --- | --- |
| 0 | 51 | 51.3 | 22 | 97.8 |
| 0.2 | 41 | 46.3 | 4 | 53 |
| 0.4 | 31.8 | 41.5 | 2 | 37.1 |
| 0.6 | 24 | 37.9 | 2 | 28.7 |
| 0.8 | 16.1 | 28.2 | 2 | 21.9 |

## What regularization is worth

<sub>**kind** python</sub>

```python
# @name What regularization is worth
import matplotlib.pyplot as plt

plt.style.use("strata")


def draw_wrong(at_width, networks):
    fig, (left, middle, right_one) = plt.subplots(1, 3, figsize=(12, 3.8))
    colors = {0: "C0", 0.4: "C1"}
    labels = {0: "right labels", 0.4: "40% made random"}
    for ax, pictures in ((left, "digits"), (middle, "photos")):
        rows = at_width[at_width["pictures"] == pictures]
        for share, color in colors.items():
            line = rows[rows["wrong"] == share].sort_values("strength")["error"]
            ax.plot(range(len(line)), line, "o-", color=color, label=labels[share])
        ax.set_xticks(range(len(STRENGTHS)), ["none", *(f"{s:g}" for s in STRENGTHS[1:])])
        ax.set_xlabel("strength of the regularization")
        ax.set_title(f"Kernel, new {pictures} wrong, %")
        ax.legend()
    runs = networks[(networks["network"] == SMALL) & (networks["pictures"] == "photos")]
    for share, color in colors.items():
        run = runs[(runs["wrong"] == share) & (runs["decay"] == 0)]
        right_one.plot(run["pass"], 100 - run["test"], color=color, label=labels[share])
    right_one.set_xlabel("passes over the photos")
    right_one.set_title("Network, new photos wrong, %")
    right_one.legend()
    fig.tight_layout()
    return fig


draw_wrong(at_width, networks)
```

![cell output](results/2.png)

## The paper's sentences

Each verdict is the result of a comparison in the cell below, so it follows the numbers
upstream. "In part" means that some of what the sentence says came out, and some did not.

Not checked: Inception and AlexNet, ImageNet, and the kernels on pictures that were first put
through filters. The paper's theorem has a proof, so there is nothing to measure.

## What the paper says, checked

<sub>**kind** python</sub>

```python
# @name What the paper says, checked
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


def cell(net, wrong, decay, column="train"):
    return table_1.loc[(net, wrong, decay), column]


def close(net, wrong, decay):
    """Is the training accuracy within a point of the paper's?"""
    return cell(net, wrong, decay) > cell(net, wrong, decay, "paper, train") - 1


NETS = (SMALL, LARGE)
noise = {
    kind: networks[networks["pictures"] == kind].iloc[-1]
    for kind in ("shuffled", "random pixels", "gaussian")
}
random_passes = passes_to(1)
longer = growth["times longer"][1.0]
rising = growth["test error"].is_monotonic_increasing
helps = {net: cell(net, 0, "yes", "test") - cell(net, 0, "no", "test") for net in NETS}
# What the best strength of regularization takes off the kernel's error, in points.
gains = regularized["labels fitted exactly"] - regularized["best strength"]
kernel_errors = exact.set_index("pictures")["wrong on new ones, %"]

claims = pd.DataFrame(
    [
        (
            "Its two plain networks fit random labels: 99.3% and 100% right in training",
            " and ".join(f"{cell(net, 1, 'no'):.1f}%" for net in NETS),
            word(close(net, 1, "no") for net in NETS),
        ),
        (
            "On new photos they are then no better than chance: 10.6% and 10.5% right",
            " and ".join(f"{cell(net, 1, 'no', 'test'):.1f}%" for net in NETS),
            word(cell(net, 1, "no", "test") < 12 for net in NETS),
        ),
        (
            "With the right labels they get 50.5% and 52.4%",
            " and ".join(f"{cell(net, 0, 'no', 'test'):.1f}%" for net in NETS),
            word(
                abs(cell(net, 0, "no", "test") - cell(net, 0, "no", "paper, test")) < 2
                for net in NETS
            ),
        ),
        (
            "Random labels take the small one 1.97 times as long to fit",
            f"{longer:.1f} times, {random_passes} passes against {passes_to(0)}",
            word([longer < 2 * 1.97]),
        ),
        (
            "Noise in place of the pictures is fitted sooner than random labels are",
            f"in {passes_to(0, pictures='gaussian')} passes",
            word(passes_to(0, pictures=kind) < random_passes for kind in noise),
        ),
        (
            "The more labels are random, the more new photos it gets wrong: 49.5% to 89.9%",
            f"{growth['test error'].iloc[0]:.1f}% to {growth['test error'].iloc[-1]:.1f}%, "
            + ("rising at every step" if rising else "but not at every step"),
            word([rising]),
        ),
        (
            "Weight decay changes little on new photos: -0.1 and +1.0 points",
            " and ".join(f"{h:+.1f}" for h in helps.values()),
            word(abs(h) < 2 for h in helps.values()),
        ),
        (
            "With weight decay they still fit random labels: 99.2% and 100%",
            " and ".join(f"{cell(net, 1, 'yes'):.1f}%" for net in NETS),
            word(close(net, 1, "yes") for net in NETS),
        ),
        (
            "A kernel that fits every label gets 1.2% of new digits wrong",
            f"{kernel_errors['digits']:.2f}%",
            word([abs(kernel_errors["digits"] - PAPER_KERNEL["digits"]) < 0.3]),
        ),
        (
            "The same on photos gets 46% wrong",
            f"{kernel_errors['photos']:.1f}%",
            word([abs(kernel_errors["photos"] - PAPER_KERNEL["photos"]) < 3]),
        ),
        (
            "Adding regularization does not improve it on digits",
            f"by {gains['digits', 0]:.2f} points at best, with {FEW:,} digits",
            word([gains["digits", 0] < 0.3]),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
```

**Output**

| the paper says | here | verdict |
| --- | --- | --- |
| Its two plain networks fit random labels: 99.3% and 100% right in training | 99.0% and 99.9% | holds |
| On new photos they are then no better than chance: 10.6% and 10.5% right | 9.2% and 10.4% | holds |
| With the right labels they get 50.5% and 52.4% | 51.0% and 52.8% | holds |
| Random labels take the small one 1.97 times as long to fit | 2.2 times, 51 passes against 23 | holds |
| Noise in place of the pictures is fitted sooner than random labels are | in 6 passes | holds |
| The more labels are random, the more new photos it gets wrong: 49.5% to 89.9% | 49.0% to 90.8%, rising at every step | holds |
| Weight decay changes little on new photos: -0.1 and +1.0 points | +0.1 and +0.0 | holds |
| With weight decay they still fit random labels: 99.2% and 100% | 98.6% and 99.9% | holds |
| A kernel that fits every label gets 1.2% of new digits wrong | 1.22% | holds |
| The same on photos gets 46% wrong | 43.2% | holds |
| Adding regularization does not improve it on digits | by 0.00 points at best, with 8,000 digits | holds |

## The main claims, tested

These are the claims the paper itself puts first, in its abstract and its list of contributions.
They were listed before anything was run. One was then split in two, because only the plain
networks are trained here and the paper's first claim is about convolutional ones. The marks to
pass were set after trial runs.

Each is tested on the paper's own setup where it can be, and then beyond it. The catalog's word
for how the paper held up comes from the first of the two, as [SCORING.md](https://github.com/bearing-research/papers/blob/main/SCORING.md) says.
A claim nobody tested does not count.

## The main claims, tested

<sub>**kind** python</sub>

```python
# @name The main claims, tested
UNTESTED = ("", "not tested")
verdict = claims["verdict"]
stopped = stopping.set_index("labels made random")
early = stopped["at best"] - stopped["at the end"]
halfway = regularized.xs(0.4, level="wrong")

MAIN = [
    (
        "Networks fit random labels perfectly, and are then at chance on new pictures",
        "abstract; table 1",
        (
            f"its two plain networks: {claims['here'][0]} in training, {claims['here'][1]} on new "
            "photos",
            word(v == "holds" for v in verdict[[0, 1]]),
        ),
        UNTESTED,
    ),
    (
        "So do state-of-the-art convolutional networks, up to ImageNet",
        "abstract; tables 1 and 2",
        UNTESTED,
        UNTESTED,
    ),
    (
        "Convolutional networks fit pictures replaced by noise as well",
        "abstract; figure 1a",
        UNTESTED,
        (
            "with a plain network, "
            + ", ".join(f"{kind} {end['train']:.1f}%" for kind, end in noise.items()),
            word(end["train"] >= 99 for end in noise.values()),
        ),
    ),
    (
        "Random labels take only a small constant factor longer to fit",
        "section 1.1; figure 1b",
        (claims["here"][3], verdict[3]),
        UNTESTED,
    ),
    (
        "New pictures go wrong steadily more often as more labels are random",
        "section 1.1; figure 1c",
        (claims["here"][5], verdict[5]),
        UNTESTED,
    ),
    (
        "Explicit regularization is neither necessary nor enough to control the error",
        "section 1.1; tables 1 and 4",
        (
            f"weight decay adds {claims['here'][6]} points, and random labels still fit",
            word(v == "holds" for v in verdict[[6, 7]]),
        ),
        (
            f"with 40% of the labels random, stopping early gains {early[0.4]:.1f} points; "
            f"with right ones, {early[0]:.1f}",
            word([early[0.4] < 2]),
        ),
    ),
    (
        "A kernel that fits every label exactly does well; on digits, regularization does not help",
        "section 5; table 3",
        (
            f"{claims['here'][8]} of digits and {claims['here'][9]} of photos wrong; "
            f"regularization gains {gains['digits', 0]:.2f} points on {FEW:,} digits",
            word(v == "holds" for v in verdict[[8, 9, 10]]),
        ),
        (
            f"with 40% of the labels of {FEW:,} pictures random, it takes the error from "
            + " and from ".join(
                f"{row['labels fitted exactly']:.1f}% to {row['best strength']:.1f}% on {name}"
                for name, row in halfway.iterrows()
            ),
            word(gains.xs(0.4, level="wrong") < 1),
        ),
    ),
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
| Networks fit random labels perfectly, and are then at chance on new pictures | abstract; table 1 | its two plain networks: 99.0% and 99.9% in training, 9.2% and 10.4% on new photos | holds |  | not tested |
| So do state-of-the-art convolutional networks, up to ImageNet | abstract; tables 1 and 2 |  | not tested |  | not tested |
| Convolutional networks fit pictures replaced by noise as well | abstract; figure 1a |  | not tested | with a plain network, shuffled 99.2%, random pixels 99.7%, gaussian 99.8% | holds |
| Random labels take only a small constant factor longer to fit | section 1.1; figure 1b | 2.2 times, 51 passes against 23 | holds |  | not tested |
| New pictures go wrong steadily more often as more labels are random | section 1.1; figure 1c | 49.0% to 90.8%, rising at every step | holds |  | not tested |
| Explicit regularization is neither necessary nor enough to control the error | section 1.1; tables 1 and 4 | weight decay adds +0.1 and +0.0 points, and random labels still fit | holds | with 40% of the labels random, stopping early gains 9.6 points; with right ones, 0.3 | does not hold |
| A kernel that fits every label exactly does well; on digits, regularization does not help | section 5; table 3 | 1.22% of digits and 43.2% of photos wrong; regularization gains 0.00 points on 8,000 digits | holds | with 40% of the labels of 8,000 pictures random, it takes the error from 10.7% to 5.4% on digits and from 63.7% to 59.0% on photos | does not hold |

## Use it

- **Your own data.** Both methods take pictures as rows of numbers, with a label from 0 to 9. For
  `learn`, put the rows through `whitened` first. For `exact_fit`, divide them by 255 as 32-bit
  numbers, as `ready` does. Give the labels to `with_wrong`, and see how well your model remembers
  nonsense.
- **Wrong labels.** `by_strength` takes the same pictures as `exact_fit`, and shows how much
  regularization is worth on them when some of the labels are wrong.
- **Another network.** Add its layers to `HIDDEN` and how far to train it to `UNTIL`.
- **Cite the paper** for the ideas: Zhang et al., *Understanding deep learning requires rethinking
  generalization*, ICLR 2017. Cite this notebook for the check.

*Data: [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), by Krizhevsky (2009), from
[its page on Hugging Face](https://huggingface.co/datasets/uoft-cs/cifar10); MNIST, by LeCun,
Cortes and Burges, from the copy PyTorch uses.*
