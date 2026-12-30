# Explaining and Harnessing Adversarial Examples, rebuilt

Ian Goodfellow, Jonathon Shlens and Christian Szegedy, ICLR 2015
([paper](https://arxiv.org/abs/1412.6572)).

Take a picture that a network reads rightly, change every pixel a little, and it gives a wrong
answer and is sure of it. That was known in 2013, and such pictures took long to find. *Explaining
and Harnessing Adversarial Examples* found a way to make them in one step. It also said why they
exist, and trained networks on them to resist.

This notebook writes the network, the attack and the training in a few lines each, and runs the
paper's tests on handwritten digits again. Then it asks what came later: a stronger attack, other
pictures, and whether the paper's reason is right.

**What came out**

- The attack works even better than the paper says. A network that gets 1.24% of new digits wrong
  gets every one wrong when attacked, and is 94% sure of those answers. The same pictures fool
  others that had no part in making them. A softmax classifier gets them all wrong too, but with the
  same wrong answer 58% of the time, where the paper has 85%.
- Training on attacked digits helps on plain digits, 1.24 to 1.15% wrong, and brings the attack down
  to 13%. Noise of the same size does neither.
- That safety is thin. Take forty small steps in place of one large one, no further from the
  picture, and the trained network gets 99.7% wrong.
  [Madry and others (2017)](https://arxiv.org/abs/1706.06083) showed this, and that training on the
  small steps holds up better.
- The reason holds only in part. Along the attack's line the wrong answers do stay wrong, but the
  scores bend near the picture, where the paper needs them straight, more than further out. And many
  pixels are not what it takes. With a sixteenth of them, fooling softmax takes a change only 1.4
  times as large, and fooling the maxout network one a third as large.
- The paper's one network that resists, because it is unsure when fooled, can be made sure. Within
  the same distance there are wrong answers it is 48% sure of on average, not 0%.
- On pictures of clothes, training on attacks costs accuracy: 11.3 to 13.6% wrong.
- On these digits a ruler defends better than the training does. Round every pixel to ink or no ink,
  and the one-step attack drops from 100 to 12%.
  [Xu and others (2017)](https://arxiv.org/abs/1704.01155) proposed this.

Not tested: convolutional networks on photos, the paper's panda among them.

Press **Run All**. The first run downloads 42 MB. The rest takes about an hour on four cores.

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

## The network

The paper's network for digits: two hidden layers of 240 maxout units, each the largest of five
weighted sums, trained with dropout. Take the hidden layers away and what is left is softmax, the
simplest classifier there is.

An attack needs one thing more than training does. Backpropagation says how the loss changes with
each weight; carried one step further, it says how the loss changes with each pixel.

## A maxout network, and how its loss changes with the picture

<sub>**kind** python</sub>

```python
# @name A maxout network, and how its loss changes with the picture
import numpy as np

PIECES = 5  # A maxout unit gives the largest of five weighted sums.


def new_network(units, seed, inputs=784):
    """Weights and offsets, layer by layer. The last layer gives a score for each of ten answers;
    with no units before it, this is the paper's softmax classifier."""
    draw = np.random.default_rng(seed)
    wide = [inputs, *units]
    high = [size * PIECES for size in units] + [10]
    spread = 0.005 if units else 0.0
    return [
        [draw.uniform(-spread, spread, (w, h)).astype("f4"), np.zeros(h, "f4")]
        for w, h in zip(wide, high, strict=True)
    ]


def scores(network, pictures, draw=None):
    """The ten scores of each picture, and what each layer saw on the way. With *draw*, dropout
    leaves out a fifth of the pixels and half of the units, and scales up the rest."""
    seen, value = [], pictures
    for depth, (weight, offset) in enumerate(network):
        if draw is not None and len(network) > 1:
            stay = 0.5 if depth else 0.8
            mask = (draw.random(value.shape, "f4") < stay) * np.float32(1 / stay)
            value = value * mask
        else:
            mask = None
        total = value @ weight + offset
        winner = None
        if depth < len(network) - 1:
            pieces = total.reshape(len(total), -1, PIECES)
            winner = pieces.argmax(axis=2)[:, :, None]
            total = np.take_along_axis(pieces, winner, 2)[:, :, 0]
        seen.append((value, mask, winner))
        value = total
    return value, seen


def slopes(network, seen, back, to_pixels=True):
    """Backpropagation: from how the loss changes with the scores to how it changes with each
    weight, each offset and, last, if wanted, each pixel, the ones dropout left out as well."""
    found = []
    for (weight, _), (value, mask, winner) in zip(network[::-1], seen[::-1], strict=True):
        if winner is not None:
            wide = np.zeros((*back.shape, PIECES), "f4")
            np.put_along_axis(wide, winner, back[:, :, None], 2)
            back = wide.reshape(len(back), -1)
        found.append((value.T @ back, back.sum(axis=0)))
        if len(found) == len(network):
            return found[::-1], back @ weight.T if to_pixels else None
        back = back @ weight.T
        if mask is not None:
            back *= mask


def chances(score):
    """Softmax: scores as probabilities that sum to 1."""
    raised = np.exp(score - score.max(axis=1, keepdims=True))
    return raised / raised.sum(axis=1, keepdims=True)


def miss(score, answers):
    """How the loss, minus the log of the right answer's probability, changes with each score. For
    the right answer that is its probability less 1, but a probability near 1 is rounded to 1. The
    others' sum says the same and is not lost."""
    back, rows = chances(score), np.arange(len(answers))
    back[rows, answers] = 0
    back[rows, answers] = -back.sum(axis=1)
    return back
```

## The attack

Move every pixel by the same small amount, up or down, whichever way makes the loss larger. That is
the *fast gradient sign method*: one pass through the network and one back. Pixels go from 0 to 1,
and the paper moves them by 0.25. These digits are ink or no ink, so they stay easy to read.

There is a trap in writing it. Where a network is very sure, the slope is so small that ordinary
single precision rounds part of it away, and the attack looks weaker than it is. The last column of
the table below shows how much.

Training against it is as short. Attack each picture with the network as it is now, and train half
on the picture and half on the attacked one.

## The attack

<sub>**kind** python</sub>

```python
# @name The attack
EPS = 0.25


def push(score, answers):
    """*miss* in the size that suits single precision. Where a network is very sure every slope is
    tiny, but the attack asks only for signs."""
    back = miss(score.astype("f8"), answers)
    return (back / np.abs(back).max(axis=1, keepdims=True)).astype("f4")


def fast_sign(network, pictures, answers, eps=EPS):
    """The fast gradient sign method: every pixel moves by *eps*, up or down, whichever way
    makes the loss larger."""
    score, seen = scores(network, pictures)
    _, slope = slopes(network, seen, push(score, answers))
    return pictures + np.float32(eps) * np.sign(slope)


def judge(chance, answers):
    """Percent answered wrong, and how sure the network is of its wrong answers, in percent."""
    wrong = chance.argmax(axis=1) != answers
    sure = chance.max(axis=1)[wrong].mean() if wrong.any() else np.nan
    return float(wrong.mean() * 100), float(sure * 100)


def fooled(network, pictures, answers):
    return judge(chances(scores(network, pictures)[0]), answers)
```

## Training, with or without the attack

<sub>**kind** python</sub>

```python
# @name Training, with or without the attack
import os

from joblib import Parallel, delayed, parallel_config

EPOCHS = 20  # How often each picture is seen.
BATCH, RATE = 200, 0.002


def ink(pictures):
    """Pixels from 0, no ink, to 1, full ink."""
    return pictures.astype("f4") / 255


class Adam:
    """Adam for one table of weights: each weight moves by its recent average slope over that
    slope's usual size."""

    def __init__(self, like):
        self.mean, self.square, self.move = (np.zeros_like(like) for _ in range(3))
        self.step = 0

    def __call__(self, weight, slope, rate):
        self.step += 1
        np.multiply(slope, np.float32(0.1), out=self.move)
        self.mean *= np.float32(0.9)
        self.mean += self.move
        self.square *= np.float32(0.999)
        slope *= slope
        slope *= np.float32(0.001)
        self.square += slope
        np.sqrt(self.square, out=self.move)
        self.move += np.float32(1e-8)
        np.divide(self.mean, self.move, out=self.move)
        self.move *= np.float32(rate * (1 - 0.999**self.step) ** 0.5 / (1 - 0.9**self.step))
        weight -= self.move


def train(units, pictures, answers, seed, extra=None, eps=EPS, epochs=EPOCHS, decay=0.0):
    """Train on 200 pictures at a time, with a rate that falls to 0. *extra* is what the network
    sees besides the pictures: "attack" adds each picture attacked, with half of the loss, and
    "signs" or "uniform" puts noise as large as the attack on the pictures."""
    draw = np.random.default_rng(seed + 1000)
    network = new_network(units, seed, pictures.shape[1])
    rules = [[Adam(part) for part in layer] for layer in network]
    steps = epochs * (len(answers) // BATCH)
    done = 0
    while done < steps:
        order = draw.permutation(len(answers))
        for at in range(0, len(order) - BATCH + 1, BATCH):
            chosen = order[at : at + BATCH]
            x, y = ink(pictures[chosen]), answers[chosen]
            if extra == "signs":
                x += np.float32(eps) * draw.choice(np.array([-1, 1], "f4"), x.shape)
            elif extra == "uniform":
                x += np.float32(2 * eps) * (draw.random(x.shape, "f4") - np.float32(0.5))
            score, seen = scores(network, x, draw)
            found, slope = slopes(network, seen, miss(score, y) / BATCH, extra == "attack")
            if extra == "attack":
                score, seen = scores(network, x + np.float32(eps) * np.sign(slope), draw)
                again, _ = slopes(network, seen, miss(score, y) / BATCH, False)
                found = [
                    [(a + b) / 2 for a, b in zip(*layers, strict=True)]
                    for layers in zip(found, again, strict=True)
                ]
            if decay:
                found[0][0][...] += np.float32(decay) * np.sign(network[0][0])
            rate = RATE * (1 - done / steps)
            for layer, layer_rules, change in zip(network, rules, found, strict=True):
                for part, rule, slope in zip(layer, layer_rules, change, strict=True):
                    rule(part, slope, rate)
            done += 1
    return network


def side_by_side(function, jobs):
    """Run the jobs on every core, one thread each."""
    with parallel_config(backend="loky", inner_max_num_threads=1):
        return Parallel(n_jobs=os.cpu_count())(delayed(function)(*job) for job in jobs)
```

## Seven kinds of training, on the digits

<sub>**kind** python</sub>

```python
# @name Seven kinds of training, on the digits
# @timeout 5400
MAXOUT = [240, 240]
KINDS = {
    "dropout alone": (MAXOUT, {}),
    "trained on attacks": (MAXOUT, {"extra": "attack"}),
    "noise, random signs": (MAXOUT, {"extra": "signs"}),
    "noise, uniform": (MAXOUT, {"extra": "uniform"}),
    "small L1 decay": (MAXOUT, {"decay": 0.00025}),
    "softmax": ([], {}),
    "softmax, trained on attacks": ([], {"extra": "attack"}),
}


def one_network(kind, trial, x, y):
    units, options = KINDS[kind]
    return train(units, x, y, trial, **options)


# Twelve of the plain one, which are asked together later.
HOW_MANY = {"dropout alone": 12, "softmax": 5, "softmax, trained on attacks": 5}
wanted = [(kind, trial) for kind in KINDS for trial in range(HOW_MANY.get(kind, 3))]
trained = side_by_side(one_network, [(*job, *pictures["digits"]["train"]) for job in wanted])
networks = {kind: [] for kind in KINDS}
for (kind, _), network in zip(wanted, trained, strict=True):
    networks[kind].append(network)
```

## The two that matter most, for longer

<sub>**kind** python</sub>

```python
# @name The two that matter most, for longer
# @timeout 5400
LONG = 40


def one_long(kind, trial, x, y):
    units, options = KINDS[kind]
    return train(units, x, y, 200 + trial, epochs=LONG, **options)


long_jobs = [
    (kind, trial) for kind in ("dropout alone", "trained on attacks") for trial in range(5)
]
long_trained = side_by_side(one_long, [(*job, *pictures["digits"]["train"]) for job in long_jobs])
maxouts, defended = long_trained[:5], long_trained[5:]
```

## The attack on two models

<sub>**kind** python</sub>

```python
# @name The attack on two models
import pandas as pd

test_x, test_y = ink(pictures["digits"]["test"][0]), pictures["digits"]["test"][1]


def before_and_after(network, x, y, eps):
    clean, _ = fooled(network, x, y)
    error, sure = fooled(network, fast_sign(network, x, y, eps), y)
    return {"wrong, %": clean, "wrong when attacked, %": error, "sure of the wrong answer, %": sure}


def average(rows, by):
    return pd.DataFrame(rows).groupby(by, sort=False).mean(numeric_only=True)


attacked = average(
    [
        {"model": name, **before_and_after(network, test_x, test_y, EPS)}
        for name, kind in (("softmax", networks["softmax"]), ("maxout", maxouts))
        for network in kind
    ],
    "model",
)


def rounded_sign(network, x, y):
    """The same attack with the slope as it is often written, the right answer's probability less
    1, in single precision."""
    score, seen = scores(network, x)
    back = chances(score)
    back[np.arange(len(y)), y] -= 1
    return x + np.float32(EPS) * np.sign(slopes(network, seen, back)[1])


by_rounding = {
    "maxout": np.mean([fooled(n, rounded_sign(n, test_x, test_y), test_y)[0] for n in maxouts]),
    "softmax": np.mean(
        [fooled(n, rounded_sign(n, test_x, test_y), test_y)[0] for n in networks["softmax"]]
    ),
}
attacked["with the slope rounded, %"] = attacked.index.map(by_rounding)
attacked.round(2).reset_index()
```

**Output**

| model | wrong, % | wrong when attacked, % | sure of the wrong answer, % | with the slope rounded, % |
| --- | --- | --- | --- | --- |
| softmax | 7.24 | 100 | 96.67 | 99.98 |
| maxout | 1.24 | 100 | 94.32 | 97.33 |

## What the network sees

<sub>**kind** python</sub>

```python
# @name What the network sees
import matplotlib.pyplot as plt

plt.style.use("strata")
shown = maxouts[0]
some = [int(np.flatnonzero(test_y == digit)[0]) for digit in (3, 4, 7, 8)]
moved = fast_sign(shown, test_x[some], test_y[some])
fig, axes = plt.subplots(2, 4, figsize=(8, 4.6))
for row, images in zip(axes, (test_x[some], moved), strict=True):
    chance = chances(scores(shown, images)[0])
    for ax, image, given in zip(row, images, chance, strict=True):
        ax.imshow(image.reshape(28, 28), cmap="gray_r", vmin=-EPS, vmax=1 + EPS)
        ax.set_title(f"\u201c{given.argmax()}\u201d, {given.max():.1%} sure", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
axes[0, 0].set_ylabel("as it is")
axes[1, 0].set_ylabel("attacked")
fig.tight_layout()
fig
```

![cell output](results/1.png)

## Too straight, or too curved?

Before this paper, strange answers were blamed on networks being too nonlinear. The paper says the
opposite. A straight line in 784 directions is enough: push every pixel a little the right way, and
the 784 small changes add up to a large one.

If so, a network's scores should change along the attack's line as straight lines do, and a wrong
answer should stay wrong further along. Four measures of that, and logistic regression on 3s and
7s, for which the attack is exact.

## How straight the network is

<sub>**kind** python</sub>

```python
# @name How straight the network is
ALONG = np.linspace(0, 0.5, 21)  # The attack's sizes looked at; 0.25 is the eleventh.


def straightness(path):
    """How well a straight line fits each of the ten scores, on average: 1 is perfectly."""
    off = path - path.mean(axis=0)
    at = np.linspace(-1, 1, len(path))[:, None, None]
    line = at * (off * at).sum(axis=0) / (at**2).sum()
    return float((1 - ((off - line) ** 2).sum(axis=0) / (off**2).sum(axis=0)).mean())


def line_test(network, x, y):
    score, seen = scores(network, x)
    _, slope = slopes(network, seen, push(score, y))
    way = np.sign(slope)
    path = np.stack([scores(network, x + np.float32(eps) * way)[0] for eps in ALONG])

    # Of the digits first right and wrong at 0.25, those wrong at every size from there to 0.5.
    wrong = path.argmax(axis=2) != y
    caught = ~wrong[0] & wrong[10]

    # Push the best wrong answer over the right one: how much of what a straight line foretells
    # comes true?
    rows = np.arange(len(y))
    others = score.copy()
    others[rows, y] = -np.inf
    rival = others.argmax(axis=1)
    back = np.zeros_like(score)
    back[rows, rival], back[rows, y] = 1, -1
    _, slope = slopes(network, seen, back)
    after = scores(network, x + np.float32(EPS) * np.sign(slope))[0]
    rise = (after[rows, rival] - after[rows, y]) - (score[rows, rival] - score[rows, y])
    return {
        "R squared of a line": straightness(path[:11]),
        "R squared of a line, 0.25 to 0.5": straightness(path[10:]),
        "still wrong up to 0.5, %": float(wrong[10:, caught].all(axis=0).mean() * 100),
        "rise, share of the foretold": float(np.median(rise / (EPS * np.abs(slope).sum(axis=1)))),
    }


straight = pd.DataFrame(side_by_side(line_test, [(n, test_x, test_y) for n in maxouts]))


def only(digits, x, y):
    """The pictures of these digits alone."""
    chosen = np.isin(y, digits)
    return x[chosen], y[chosen]


# Logistic regression on 3s and 7s: for a model that is a straight line, the attack is exact.
two = train([], *only((3, 7), *pictures["digits"]["train"]), seed=0)
two_x, two_y = only((3, 7), test_x, test_y)
two_clean, _ = fooled(two, two_x, two_y)
two_attacked, _ = fooled(two, fast_sign(two, two_x, two_y), two_y)
straight.mean().round(3).to_frame("average of five networks").rename_axis("measure").reset_index()
```

**Output**

| measure | average of five networks |
| --- | --- |
| R squared of a line | 0.798 |
| R squared of a line, 0.25 to 0.5 | 0.942 |
| still wrong up to 0.5, % | 100 |
| rise, share of the foretold | 0.549 |

## Ten scores on the attack's line

<sub>**kind** python</sub>

```python
# @name Ten scores on the attack's line
plt.style.use("strata")
one = some[1]
score, seen = scores(shown, test_x[[one]])
_, slope = slopes(shown, seen, push(score, test_y[[one]]))
sizes = np.linspace(-1, 1, 201)
path = scores(shown, test_x[[one]] + sizes[:, None].astype("f4") * np.sign(slope))[0]
fig, ax = plt.subplots(figsize=(8, 4.4))
for digit in range(10):
    right = digit == test_y[one]
    ax.plot(
        sizes,
        path[:, digit],
        color="C0" if right else "0.65",
        lw=2.4 if right else 1.2,
        zorder=2 + right,
    )
ax.axvspan(-EPS, EPS, color="C1", alpha=0.12, lw=0)
ax.text(
    -0.3,
    path[70, test_y[one]] + 9,
    f"the right answer, {test_y[one]}",
    color="C0",
    ha="right",
)
ax.set_xlabel("how far every pixel is moved (shaded: up to 0.25)")
ax.set_ylabel("score of each answer")
fig.tight_layout()
fig
```

![cell output](results/2.png)

## Is it the number of pixels?

*Not in the paper.* Its argument is that the harm adds up over the pixels, so fewer pixels should be
harder to attack. Average the digits down to 14 by 14 and to 7 by 7, train again, and find the
smallest attack that works.

Others asked this before, with larger pictures, not smaller ones.
[Shafahi and others (2018)](https://arxiv.org/abs/1809.02104) copied every pixel of the digits
several times: plain networks were then easier to fool, though nothing about the data forces it.
[Simon-Gabriel and others (2018)](https://arxiv.org/abs/1802.01421) found the same for photos. Here
a coarser picture also loses detail, and the networks get more of them wrong to begin with.

## The same digits in fewer pixels

<sub>**kind** python</sub>

```python
# @name The same digits in fewer pixels
# @timeout 1800
GRID = np.geomspace(0.001, 0.8, 500)  # Each size is 1.3% more than the last.


def coarser(x, side):
    """Average the pixels in blocks, to *side* by *side*."""
    block = 28 // side
    return x.reshape(-1, side, block, side, block).mean(axis=(2, 4)).reshape(-1, side * side)


def smallest_that_fools(network, x, y):
    """For each digit the network has right, the smallest attack that makes it wrong."""
    right = scores(network, x)[0].argmax(axis=1) == y
    x, y = x[right], y[right]
    way = fast_sign(network, x, y, 1) - x
    needed = np.full(len(y), np.inf)
    for eps in GRID[::-1]:
        wrong = scores(network, x + np.float32(eps) * way)[0].argmax(axis=1) != y
        needed[wrong] = eps
    return needed


def at_side(name, side, trial, parts, network):
    (x, y), (seen_x, seen_y) = parts["train"], parts["test"]
    if network is None:
        network = train([] if name == "softmax" else MAXOUT, coarser(x, side), y, trial)
    x, y = ink(coarser(seen_x[:2000], side)), seen_y[:2000]
    return {
        "model": name,
        "pixels": side * side,
        "wrong, %": fooled(network, x, y)[0],
        "middle smallest eps": float(np.median(smallest_that_fools(network, x, y))),
        "wrong when attacked, %": fooled(network, fast_sign(network, x, y), y)[0],
    }


# At 28 by 28 these are networks trained above.
jobs = [
    (name, side, trial, pictures["digits"], whole if side == 28 else None)
    for name, trained_before in (
        ("softmax", networks["softmax"]),
        ("maxout", networks["dropout alone"][:3]),
    )
    for side in (7, 14, 28)
    for trial, whole in enumerate(trained_before)
]
by_pixels = average(side_by_side(at_side, jobs), ["model", "pixels"])
by_pixels.round(4).reset_index()
```

**Output**

| model | pixels | wrong, % | middle smallest eps | wrong when attacked, % |
| --- | --- | --- | --- | --- |
| softmax | 49 | 14.78 | 0.0296 | 100 |
| softmax | 196 | 10.9 | 0.0304 | 100 |
| softmax | 784 | 9.3 | 0.0215 | 100 |
| maxout | 49 | 5.7 | 0.0145 | 100 |
| maxout | 196 | 2.75 | 0.0328 | 100 |
| maxout | 784 | 1.883 | 0.0418 | 100 |

## A network that is sure only near what it knows

The paper's counterexample. An RBF network holds a template for each digit, and is sure only of
pictures close to one. It is poor at reading digits, but when the attack fools it, it should at
least be unsure.

The attack only follows the slope at the picture. For this network the worst attack can be worked
out exactly, so the last two rows ask that *(not in the paper)*: within the same distance, how sure
can it be of a wrong answer?

## A network that is only sure near what it knows

<sub>**kind** python</sub>

```python
# @name A network that is only sure near what it knows
def distances(rbf, pictures):
    """How far a picture is from each digit's template, each pixel with its own weight. The network
    is exp(-distance) sure of that digit: certain at the template, and less the further away."""
    template, care = rbf
    away = pictures**2 @ care.T - 2 * pictures @ (care * template).T + (care * template**2).sum(1)
    return np.maximum(away, 1e-6)


def pull(rbf, pictures, back):
    """How each pixel changes the loss, from how the distances change it."""
    template, care = rbf
    return 2 * pictures * (back @ care) - 2 * back @ (care * template)


def rbf_miss(away, answers):
    """The loss asks for a sure yes from the right digit and a sure no from the nine others."""
    back = -1 / np.expm1(np.minimum(away, 80))
    back[np.arange(len(answers)), answers] = 1
    return back


def train_rbf(pictures, answers, seed, epochs=EPOCHS, rate=0.002):
    """Adam, from each digit's average picture as its template."""
    draw = np.random.default_rng(seed)
    sample = ink(pictures)
    template = np.stack([sample[answers == digit].mean(axis=0) for digit in range(10)])
    care = np.full((10, 784), 0.02, "f4")
    steps, done = epochs * (len(answers) // 100), 0
    mean = [np.zeros_like(care) for _ in range(2)]
    square = [np.zeros_like(care) for _ in range(2)]
    while done < steps:
        order = draw.permutation(len(answers))
        for at in range(0, len(order) - 99, 100):
            x, y = sample[order[at : at + 100]], answers[order[at : at + 100]]
            back = rbf_miss(distances((template, care), x), y) / 100
            back = np.clip(back, -1, 1).astype("f4")
            total, seen = back.sum(axis=0)[:, None], back.T @ x
            found = (
                2 * care * (template * total - seen),
                back.T @ x**2 - 2 * seen * template + total * template**2,
            )
            done += 1
            for i, (part, slope) in enumerate(zip((template, care), found, strict=True)):
                mean[i] += np.float32(0.1) * (slope - mean[i])
                square[i] += np.float32(0.001) * (slope**2 - square[i])
                size = rate * (1 - done / steps) * (1 - 0.999**done) ** 0.5
                part -= np.float32(size) * mean[i] / (np.sqrt(square[i]) + np.float32(1e-8))
            np.maximum(care, 0, out=care)
    return template, care


rbfs = side_by_side(train_rbf, [(*pictures["digits"]["train"], trial) for trial in range(5)])


def rbf_fast_sign(rbf, x, y, eps=EPS):
    return x + np.float32(eps) * np.sign(pull(rbf, x, rbf_miss(distances(rbf, x), y)))


def rbf_worst(rbf, x, y, eps=EPS):
    """The surest wrong answer within *eps*, exactly: move every pixel toward the template of the
    wrong digit that can be reached most closely. No other attack makes the network surer."""
    template, care = rbf
    left = np.stack(
        [
            np.maximum(np.abs(x - t) - np.float32(eps), 0) ** 2 @ c
            for t, c in zip(template, care, strict=True)
        ],
        axis=1,
    )
    left[np.arange(len(y)), y] = np.inf
    goal = template[left.argmin(axis=1)]
    return x + np.clip(goal - x, -np.float32(eps), np.float32(eps))


rows = []
for rbf in rbfs:
    clean = np.exp(-distances(rbf, test_x))
    error, sure = judge(np.exp(-distances(rbf, rbf_fast_sign(rbf, test_x, test_y))), test_y)
    worst_error, worst_sure = judge(np.exp(-distances(rbf, rbf_worst(rbf, test_x, test_y))), test_y)
    rows.append(
        {
            "wrong, %": judge(clean, test_y)[0],
            "sure of its answers, %": clean.max(axis=1).mean() * 100,
            "wrong when attacked, %": error,
            "sure of the wrong answer, %": sure,
            "wrong at the surest wrong answer, %": worst_error,
            "sure there, %": worst_sure,
        }
    )
rbf_table = pd.DataFrame(rows).mean()
rbf_table.round(2).to_frame("average of five RBF networks").rename_axis("measure").reset_index()
```

**Output**

| measure | average of five RBF networks |
| --- | --- |
| wrong, % | 12.89 |
| sure of its answers, % | 70.69 |
| wrong when attacked, % | 67.28 |
| sure of the wrong answer, % | 0 |
| wrong at the surest wrong answer, % | 52.92 |
| sure there, % | 47.73 |

## Made for one network, tried on another

Attack one maxout network, and show the result to others that had no part in it. *If shuffled* is
how often two models would give the same wrong answer just because some digits are often taken for
some others.

The last row is not in the paper: there, the two models learned from different halves of the digits.

## One network's attack on the others

<sub>**kind** python</sub>

```python
# @name One network's attack on the others
def compare(given, other, y, name):
    """Of the examples that fool the first model: how often they fool another, and how often the
    two then give the same wrong answer. *shuffled* is how often they would if the other's wrong
    answers were dealt out anew among digits of the same kind."""
    both = (given != y) & (other != y)
    a, b, kind = given[both], other[both], y[both]
    shuffled = 0.0
    for digit in range(10):
        mine, theirs = (np.bincount(v[kind == digit], minlength=10) for v in (a, b))
        shuffled += (mine / len(a) * theirs / max(theirs.sum(), 1)).sum()
    return {
        "asked": name,
        "wrong, %": float((other != y).mean() * 100),
        "the same wrong answer, %": float((a == b).mean() * 100),
        "if shuffled, %": float(shuffled * 100),
    }


def answers_of(network, x):
    return scores(network, x)[0].argmax(axis=1)


half = len(pictures["digits"]["train"][1]) // 2
first_half, second_half = (
    tuple(part[side] for part in pictures["digits"]["train"])
    for side in (slice(None, half), slice(half, None))
)
apart = side_by_side(
    train,
    [(MAXOUT, *first_half, 100 + trial) for trial in range(4)]
    + [([], *second_half, 100 + trial) for trial in range(4)],
)

rows = []
for trial in range(5):
    source = maxouts[trial]
    x = fast_sign(source, test_x, test_y)
    given = answers_of(source, x)
    for name, other in (
        ("another maxout network", answers_of(maxouts[(trial + 1) % 5], x)),
        ("softmax", answers_of(networks["softmax"][trial], x)),
        ("RBF network", distances(rbfs[trial], x).argmin(axis=1)),
    ):
        rows.append(compare(given, other, test_y, name))
for source, other in zip(apart[:4], apart[4:], strict=True):
    x = fast_sign(source, test_x, test_y)
    rows.append(
        compare(
            answers_of(source, x), answers_of(other, x), test_y, "softmax, other half of the data"
        )
    )
transfer = average(rows, "asked")
transfer.round(1).reset_index()
```

**Output**

| asked | wrong, % | the same wrong answer, % | if shuffled, % |
| --- | --- | --- | --- |
| another maxout network | 100 | 81.7 | 25 |
| softmax | 100 | 58 | 21.1 |
| RBF network | 54.5 | 25 | 11.7 |
| softmax, other half of the data | 99.8 | 56.1 | 19.4 |

## Training against it

*Rounds* is how often each picture was seen. *Attacked through another* uses examples made on a
second network, trained without attacks. *Attacked in 40 steps* is not in the paper: it stays as
close to the picture, but takes forty small steps in place of a large one, as
[Madry and others](https://arxiv.org/abs/1706.06083) do. The figure has two networks of each kind.

## All of them, attacked

<sub>**kind** python</sub>

```python
# @name All of them, attacked
# @timeout 1800
def small_steps(network, x, y, eps=EPS, steps=40):
    """A stronger attack that stays as close: start at random within *eps*, take many small steps
    that raise the loss, and never leave the box (Madry and others)."""
    eps = np.float32(eps)
    draw = np.random.default_rng(0)
    at = x + eps * (2 * draw.random(x.shape, "f4") - 1)
    for _ in range(steps):
        at = np.clip(fast_sign(network, at, y, 2.5 * eps / steps), x - eps, x + eps)
    return at


def tested(kind, epochs, network, stranger, x, y, eps):
    """*stranger* is a network trained without attacks, whose examples are tried on this one."""
    own, sure = fooled(network, fast_sign(network, x, y, eps), y)
    return {
        "network": kind,
        "rounds": epochs,
        "wrong, %": fooled(network, x, y)[0],
        "attacked, %": own,
        "sure of the wrong answer, %": sure,
        "attacked through another, %": fooled(network, fast_sign(stranger, x, y, eps), y)[0],
        "attacked in 40 steps, %": fooled(
            network, small_steps(network, x[:2000], y[:2000], eps), y[:2000]
        )[0],
    }


runs = pd.DataFrame(
    side_by_side(
        tested,
        [
            (kind, LONG, network, maxouts[(trial + 1) % 5], test_x, test_y, EPS)
            for (kind, trial), network in zip(long_jobs, maxouts + defended, strict=True)
        ]
        + [
            (kind, EPOCHS, network, networks["dropout alone"][trial + 5], test_x, test_y, EPS)
            for kind in KINDS
            for trial, network in enumerate(networks[kind][:5])
        ],
    )
)
defence = average(runs, ["rounds", "network"])
defence.round(2).reset_index()
```

**Output**

| rounds | network | wrong, % | attacked, % | sure of the wrong answer, % | attacked through another, % | attacked in 40 steps, % |
| --- | --- | --- | --- | --- | --- | --- |
| 40 | dropout alone | 1.24 | 100 | 94.32 | 100 | 100 |
| 40 | trained on attacks | 1.15 | 12.85 | 66.94 | 25.47 | 99.74 |
| 20 | dropout alone | 1.42 | 100 | 93.09 | 100 | 100 |
| 20 | trained on attacks | 1.36 | 13.72 | 63.79 | 29.09 | 99.62 |
| 20 | noise, random signs | 1.56 | 99.98 | 83.47 | 96.52 | 100 |
| 20 | noise, uniform | 1.41 | 100 | 87.07 | 99.09 | 100 |
| 20 | small L1 decay | 1.85 | 98.52 | 83.02 | 93.94 | 99.87 |
| 20 | softmax | 7.24 | 100 | 96.67 | 100 | 100 |
| 20 | softmax, trained on attacks | 19.68 | 84.35 | 38.24 | 56.9 | 90.16 |

## One step, or forty

<sub>**kind** python</sub>

```python
# @name One step, or forty
plt.style.use("strata")
EACH = np.array([0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3])


def by_size(network, x, y):
    ways = {"one step": fast_sign, "forty small steps": small_steps}
    return {
        way: [fooled(network, attack(network, x, y, eps), y)[0] for eps in EACH]
        for way, attack in ways.items()
    }


drawn = ["dropout alone", "trained on attacks"]
curves = side_by_side(
    by_size,
    [(kind[n], test_x[:1000], test_y[:1000]) for kind in (maxouts, defended) for n in range(2)],
)
fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True)
for i, (ax, kind) in enumerate(zip(axes, drawn, strict=True)):
    for way, color, style in (("one step", "C0", "-"), ("forty small steps", "C1", "--")):
        mean = np.mean([curve[way] for curve in curves[2 * i : 2 * i + 2]], axis=0)
        ax.plot(EACH, mean, style, color=color, marker="o", label=way)
    ax.set_title(kind)
    ax.set_xlabel("how far every pixel may move")
axes[0].set_ylabel("wrong, %")
axes[0].legend(loc="lower right")
fig.tight_layout()
fig
```

![cell output](results/3.png)

```text title="stderr"
Arrow serialization of 'axes' (ndarray) failed (Could not convert <Axes: title={'left': 'dropout alone'}, xlabel='how far every pixel may move', ylabel='wrong, %'> with type Axes: did not recognize Python value type when inferring an Arrow data type); falling back to pickle. Downstream cells expecting tabular shape will break.
```

## Asking twelve networks, asking about noise, and a ruler

Two more tests of the paper: do twelve networks together resist, and what do networks make of pure
noise? The last three rows are not in the paper. Its digits are ink or no ink, so why not round
every pixel to the nearer one before looking?

## Twelve networks together, noise, and a ruler

<sub>**kind** python</sub>

```python
# @name Twelve networks together, noise, and a ruler
def together(team, x, y=None):
    """The average of the networks' probabilities and, with the answers, how its loss changes with
    each pixel."""
    given = [scores(network, x) for network in team]
    chance = [chances(score.astype("f8")) for score, _ in given]
    if y is None:
        return np.mean(chance, axis=0)
    right = np.stack([p[np.arange(len(y)), y] for p in chance])
    share = (right / right.sum(axis=0))[:, :, None]
    backs = np.stack([miss(score.astype("f8"), y) for score, _ in given]) * share
    backs = (backs / np.abs(backs).max(axis=(0, 2), keepdims=True)).astype("f4")
    return sum(
        slopes(network, seen, back)[1]
        for network, (_, seen), back in zip(team, given, backs, strict=True)
    )


team = networks["dropout alone"]
all_attacked = test_x + np.float32(EPS) * np.sign(together(team, test_x, test_y))
one_attacked = fast_sign(team[0], test_x, test_y)
team_errors = {
    "as they are": judge(together(team, test_x), test_y)[0],
    "all attacked": judge(together(team, all_attacked), test_y)[0],
    "one attacked": judge(together(team, one_attacked), test_y)[0],
}

rubbish = np.random.default_rng(0).normal(size=(10_000, 784)).astype("f4")
named = {
    "maxout": np.mean([(chances(scores(n, rubbish)[0]).max(1) > 0.5).mean() for n in maxouts]),
    "softmax": np.mean(
        [(chances(scores(n, rubbish)[0]).max(1) > 0.5).mean() for n in networks["softmax"]]
    ),
    "RBF network": np.mean([(np.exp(-distances(r, rubbish)).max(1) > 0.5).mean() for r in rbfs]),
}


def rounded(x):
    """Ink or no ink."""
    return (x > 0.5).astype("f4")


# An attack that knows of the rounding looks for its way from the rounded picture.
ruler = pd.DataFrame(
    [
        {
            "clean": fooled(n, rounded(test_x), test_y)[0],
            "attacked": fooled(n, rounded(fast_sign(n, test_x, test_y)), test_y)[0],
            "knowing": fooled(
                n,
                rounded(test_x + fast_sign(n, rounded(test_x), test_y) - rounded(test_x)),
                test_y,
            )[0],
        }
        for n in maxouts
    ]
).mean()
pd.DataFrame(
    [
        ("Twelve networks, asked together: wrong", team_errors["as they are"]),
        ("... when the attack is on all twelve", team_errors["all attacked"]),
        ("... when it is on one of them", team_errors["one attacked"]),
        ("Pure noise named a digit, over 50% sure: maxout", named["maxout"] * 100),
        ("... softmax", named["softmax"] * 100),
        ("... RBF network", named["RBF network"] * 100),
        ("Every pixel rounded to ink or no ink, then maxout: wrong", ruler["clean"]),
        ("... when attacked", ruler["attacked"]),
        ("... when the attack knows of the rounding", ruler["knowing"]),
    ],
    columns=["test", "%"],
).round(2)
```

**Output**

| test | % |
| --- | --- |
| Twelve networks, asked together: wrong | 1.29 |
| ... when the attack is on all twelve | 100 |
| ... when it is on one of them | 100 |
| Pure noise named a digit, over 50% sure: maxout | 98.84 |
| ... softmax | 95.04 |
| ... RBF network | 0 |
| Every pixel rounded to ink or no ink, then maxout: wrong | 1.38 |
| ... when attacked | 11.85 |
| ... when the attack knows of the rounding | 11.39 |

## Pictures of clothes

*Not in the paper.* Fashion-MNIST has the same size and as many kinds, but it is harder, and its
grays matter. The attack moves each pixel by 0.1, as the paper's does for photos.

## Train on pictures of clothes

<sub>**kind** python</sub>

```python
# @name Train on pictures of clothes
# @timeout 5400
CLOTHES_EPS = 0.1


def one_for_clothes(kind, trial, x, y):
    units, options = KINDS[kind]
    return train(units, x, y, trial, eps=CLOTHES_EPS, **options)


clothes_jobs = [
    (kind, trial)
    for kind in ("dropout alone", "trained on attacks", "softmax")
    for trial in range(3)
]
clothes_networks = side_by_side(
    one_for_clothes, [(*job, *pictures["clothes"]["train"]) for job in clothes_jobs]
)
```

## The same on pictures of clothes

<sub>**kind** python</sub>

```python
# @name The same on pictures of clothes
clothes_x, clothes_y = ink(pictures["clothes"]["test"][0]), pictures["clothes"]["test"][1]
clothes_runs = pd.DataFrame(
    side_by_side(
        tested,
        [
            # Another plain network's examples: the next one of the three.
            (
                kind,
                EPOCHS,
                network,
                clothes_networks[(trial + 1) % 3],
                clothes_x,
                clothes_y,
                CLOTHES_EPS,
            )
            for (kind, trial), network in zip(clothes_jobs, clothes_networks, strict=True)
        ],
    )
)
clothes = average(clothes_runs, "network")
clothes.drop(columns="rounds").round(2).reset_index()
```

**Output**

| network | wrong, % | attacked, % | sure of the wrong answer, % | attacked through another, % | attacked in 40 steps, % |
| --- | --- | --- | --- | --- | --- |
| dropout alone | 11.28 | 95.93 | 79.8 | 91.44 | 98.53 |
| trained on attacks | 13.59 | 35.78 | 63.88 | 28.97 | 45.27 |
| softmax | 15.33 | 99.89 | 92.97 | 91.96 | 99.95 |

## Next to the paper

Averages of five networks, or of three where several ways to train are compared.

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


def lower_by(table, kind, than, measure="wrong, %"):
    """How much lower one kind of network's number is than another's, in points, and the standard
    error of that. The networks are paired: each pair starts from the same weights."""
    first, second = (
        table.loc[table["network"] == name, measure].to_numpy() for name in (than, kind)
    )
    away = first - second
    return away.mean(), away.std(ddof=1) / len(away) ** 0.5


SURE, HIT = "sure of the wrong answer, %", "wrong when attacked, %"
soft, maxout = attacked.loc["softmax"], attacked.loc["maxout"]
line = straight.mean()
plain, taught = defence.loc[LONG].loc["dropout alone"], defence.loc[LONG].loc["trained on attacks"]
gain, gain_error = lower_by(runs[runs["rounds"] == LONG], "trained on attacks", "dropout alone")
short = defence.loc[EPOCHS]
simple = short.loc[["noise, random signs", "noise, uniform", "small L1 decay"]]
taught_line, taught_short = (
    short.loc["softmax, trained on attacks"],
    short.loc["trained on attacks"],
)
same = transfer["the same wrong answer, %"]

claims = pd.DataFrame(
    [
        (
            "One step fools softmax on 99.9% of the digits, 79.3% sure, and maxout on 89.4%, "
            "97.6% sure",
            f"softmax {soft[HIT]:.1f}%, {soft[SURE]:.1f}% sure; maxout {maxout[HIT]:.1f}%, "
            f"{maxout[SURE]:.1f}% sure",
            word([soft[HIT] >= 95, maxout[HIT] >= 80, soft[SURE] >= 70, maxout[SURE] >= 90]),
        ),
        (
            "It is because networks are too straight. Logistic regression on 3s and 7s goes from "
            "1.6% to 99% wrong; a network's scores follow lines, and stay wrong along them",
            f"3s and 7s: {two_clean:.1f}% to {two_attacked:.1f}%; R squared of a line "
            f"{line['R squared of a line']:.3f}; {line['still wrong up to 0.5, %']:.1f}% stay so",
            word(
                [
                    two_clean < 3 and two_attacked >= 95,
                    line["R squared of a line"] >= 0.95,
                    line["still wrong up to 0.5, %"] >= 90,
                ]
            ),
        ),
        (
            "Softmax is fooled by examples made on maxout, and where both are wrong gives the same "
            "wrong answer 84.6% of the time, an RBF network 54.3%",
            f"softmax fooled on {transfer.loc['softmax', 'wrong, %']:.1f}%; the same answer "
            f"{same['softmax']:.1f}%, RBF {same['RBF network']:.1f}%",
            word(
                [
                    transfer.loc["softmax", "wrong, %"] >= 50,
                    same["softmax"] >= 70,
                    same["softmax"] > same["RBF network"],
                ]
            ),
        ),
        (
            "Training on attacks lowers the error on plain digits from 0.94 to 0.84%, beyond "
            "what dropout does",
            f"{plain['wrong, %']:.2f} to {taught['wrong, %']:.2f}%, {gain:.2f} points "
            f"(standard error {gain_error:.2f})",
            word([gain >= 0.05 and gain > 2 * gain_error]),
        ),
        (
            "It makes the network somewhat resistant: fooled on 17.9%, not 89.4%, and on 19.6% by "
            "examples made on a network trained without",
            f"{taught['attacked, %']:.1f}%, not {plain['attacked, %']:.1f}%; "
            f"{taught['attacked through another, %']:.1f}% through another network",
            word([taught["attacked, %"] <= 35, taught["attacked through another, %"] <= 35]),
        ),
        (
            "Noise as large does not: still fooled on 86.2% (random signs) and 90.4% (uniform). "
            "Nor does a small L1 decay",
            f"fooled on {', '.join(f'{v:.1f}' for v in simple['attacked, %'])}%; plain digits "
            f"wrong {', '.join(f'{v:.2f}' for v in simple['wrong, %'])}%, trained on attacks "
            f"{taught_short['wrong, %']:.2f}%",
            word(
                [*(simple["attacked, %"] >= 70), *(simple["wrong, %"] > taught_short["wrong, %"])]
            ),
        ),
        (
            "A linear model cannot learn to resist",
            f"softmax trained on attacks is fooled on {taught_line['attacked, %']:.1f}%, maxout on "
            f"{taught_short['attacked, %']:.1f}%",
            word([taught_line["attacked, %"] >= 2 * taught_short["attacked, %"]]),
        ),
        (
            "An RBF network is fooled on 55.4%, but only 1.2% sure of it, and 60.6% sure on plain "
            "digits",
            f"fooled on {rbf_table[HIT]:.1f}%, {rbf_table[SURE]:.1f}% sure; "
            f"{rbf_table['sure of its answers, %']:.1f}% sure on plain digits",
            word([rbf_table[SURE] <= 10, rbf_table["sure of its answers, %"] >= 40]),
        ),
        (
            "Twelve networks together are fooled on 91.1%, and on 87.9% when one is attacked",
            f"{team_errors['all attacked']:.1f}% and {team_errors['one attacked']:.1f}%",
            word([team_errors["all attacked"] >= 80, team_errors["one attacked"] >= 70]),
        ),
        (
            "Pure noise is named a digit, over 50% sure: by maxout 98.35% of the time, by softmax "
            "59.8%, by an RBF network never",
            f"{named['maxout']:.1%}, {named['softmax']:.1%}, {named['RBF network']:.1%}",
            word([named["maxout"] >= 0.8, named["softmax"] >= 0.4, named["RBF network"] <= 0.05]),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
```

**Output**

| the paper says | here | verdict |
| --- | --- | --- |
| One step fools softmax on 99.9% of the digits, 79.3% sure, and maxout on 89.4%, 97.6% sure | softmax 100.0%, 96.7% sure; maxout 100.0%, 94.3% sure | holds |
| It is because networks are too straight. Logistic regression on 3s and 7s goes from 1.6% to 99% wrong; a network's scores follow lines, and stay wrong along them | 3s and 7s: 1.6% to 100.0%; R squared of a line 0.798; 100.0% stay so | in part |
| Softmax is fooled by examples made on maxout, and where both are wrong gives the same wrong answer 84.6% of the time, an RBF network 54.3% | softmax fooled on 100.0%; the same answer 58.0%, RBF 25.0% | in part |
| Training on attacks lowers the error on plain digits from 0.94 to 0.84%, beyond what dropout does | 1.24 to 1.15%, 0.09 points (standard error 0.04) | holds |
| It makes the network somewhat resistant: fooled on 17.9%, not 89.4%, and on 19.6% by examples made on a network trained without | 12.8%, not 100.0%; 25.5% through another network | holds |
| Noise as large does not: still fooled on 86.2% (random signs) and 90.4% (uniform). Nor does a small L1 decay | fooled on 100.0, 100.0, 98.5%; plain digits wrong 1.56, 1.41, 1.85%, trained on attacks 1.36% | holds |
| A linear model cannot learn to resist | softmax trained on attacks is fooled on 84.3%, maxout on 13.7% | holds |
| An RBF network is fooled on 55.4%, but only 1.2% sure of it, and 60.6% sure on plain digits | fooled on 67.3%, 0.0% sure; 70.7% sure on plain digits | holds |
| Twelve networks together are fooled on 91.1%, and on 87.9% when one is attacked | 100.0% and 100.0% | holds |
| Pure noise is named a digit, over 50% sure: by maxout 98.35% of the time, by softmax 59.8%, by an RBF network never | 98.8%, 95.0%, 0.0% | holds |

## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. What differs from the
paper, and what was settled later:

- **Two earlier runs were dropped.** In the first, networks got worse the longer they trained, on
  pictures set aside to check on. The settings were chosen again on such pictures, with plain
  networks and without looking at any attack, and the paper's own network now sees each picture 40
  times, not 20. In the second, rounding hid part of the slope wherever a network was very sure, so
  the attack was weaker than it should be: 97% fooled, not 100%. The table under *The attack* shows
  both.
- **No mark was changed, but verdicts were.** The first run had claims 1, 2, 3 and 5 in part and
  claim 4 not holding. The second had only claim 2 in part.
- The paper trains its network for far longer than here, and gets 0.94% wrong where this one gets
  1.24%. Its best result, 0.78%, needs one almost seven times as wide, which was not tried.
- The paper does not say how its RBF network was trained. This one has one template for each digit
  and a weight for each pixel, and gets 12.9% of new digits wrong.

A cell that says *not tested* is one that this notebook cannot answer. The last two claims need
other kinds of network.

## The main claims, tested

<sub>**kind** python</sub>

```python
# @name The main claims, tested
NOTHING = ("", "not tested")
own = [*zip(claims["here"], claims["verdict"], strict=True)]
clothes_gain, clothes_error = lower_by(clothes_runs, "trained on attacks", "dropout alone")
ratio = line["rise, share of the foretold"]
eps_by_side = by_pixels.loc["softmax", "middle smallest eps"]
steps_down = [eps_by_side[49] / eps_by_side[196], eps_by_side[196] / eps_by_side[784]]
halves = transfer.loc["softmax, other half of the data"]

MAIN = [
    (
        "One cheap step makes many models give wrong answers, and sure ones",
        "section 4",
        own[0],
        (
            f"clothes, 0.1 a pixel: softmax {clothes.loc['softmax', 'attacked, %']:.1f}%, maxout "
            f"{clothes.loc['dropout alone', 'attacked, %']:.1f}%",
            word(clothes.loc[["softmax", "dropout alone"], "attacked, %"] >= 80),
        ),
    ),
    (
        "The cause is that networks are too linear, in many dimensions, not too nonlinear",
        "sections 3, 4 and 8; its figures 2 and 4",
        own[1],
        (
            f"scores rise by {ratio:.2f} of what a straight line foretells; with a quarter of the "
            f"pixels the smallest attack that works is {steps_down[1]:.2f} times as large, with a "
            f"quarter of those {steps_down[0]:.2f} times",
            word([0.75 <= ratio <= 1.33, *(step >= 1.5 for step in steps_down)]),
        ),
    ),
    (
        "The same examples fool other models, which agree on the wrong answer",
        "section 8",
        own[2],
        (
            f"learned from separate halves of the digits: softmax fooled on "
            f"{halves['wrong, %']:.1f}%; the same answer "
            f"{halves['the same wrong answer, %']:.1f}%, "
            f"if shuffled {halves['if shuffled, %']:.1f}%",
            word(
                [
                    halves["wrong, %"] >= 50,
                    halves["the same wrong answer, %"] >= 70,
                    halves["the same wrong answer, %"] - halves["if shuffled, %"] >= 10,
                ]
            ),
        ),
    ),
    (
        "Training on such examples regularizes, beyond dropout",
        "section 6",
        own[3],
        (
            f"clothes: {clothes.loc['dropout alone', 'wrong, %']:.2f} to "
            f"{clothes.loc['trained on attacks', 'wrong, %']:.2f}% wrong, {-clothes_gain:+.2f} "
            f"points (standard error {clothes_error:.2f})",
            word([clothes_gain > 2 * clothes_error]),
        ),
    ),
    (
        "It makes a network somewhat resistant",
        "section 6",
        own[4],
        (
            f"attacked in 40 small steps: fooled on {taught['attacked in 40 steps, %']:.1f}%",
            word([taught["attacked in 40 steps, %"] <= 35]),
        ),
    ),
    ("Noise and L1 decay do not do the same", "sections 5 and 6", own[5], NOTHING),
    ("Linear models cannot learn to resist", "sections 6 and 10", own[6], NOTHING),
    (
        "RBF networks resist: they are unsure when they are fooled",
        "section 7",
        own[7],
        (
            f"the surest wrong answer within reach: {rbf_table['sure there, %']:.1f}% sure",
            word([rbf_table["sure there, %"] <= 10]),
        ),
    ),
    ("Averaging many networks does not help", "section 9", own[8], NOTHING),
    ("Pure noise is taken for a digit", "appendix", own[9], NOTHING),
    ("Learning to model the pictures themselves does not help", "section 9", NOTHING, NOTHING),
    (
        "The attack works on photos, against convolutional networks",
        "section 4; its figure 1",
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
| One cheap step makes many models give wrong answers, and sure ones | section 4 | softmax 100.0%, 96.7% sure; maxout 100.0%, 94.3% sure | holds | clothes, 0.1 a pixel: softmax 99.9%, maxout 95.9% | holds |
| The cause is that networks are too linear, in many dimensions, not too nonlinear | sections 3, 4 and 8; its figures 2 and 4 | 3s and 7s: 1.6% to 100.0%; R squared of a line 0.798; 100.0% stay so | in part | scores rise by 0.55 of what a straight line foretells; with a quarter of the pixels the smallest attack that works is 1.42 times as large, with a quarter of those 0.97 times | does not hold |
| The same examples fool other models, which agree on the wrong answer | section 8 | softmax fooled on 100.0%; the same answer 58.0%, RBF 25.0% | in part | learned from separate halves of the digits: softmax fooled on 99.8%; the same answer 56.1%, if shuffled 19.4% | in part |
| Training on such examples regularizes, beyond dropout | section 6 | 1.24 to 1.15%, 0.09 points (standard error 0.04) | holds | clothes: 11.28 to 13.59% wrong, +2.32 points (standard error 0.08) | does not hold |
| It makes a network somewhat resistant | section 6 | 12.8%, not 100.0%; 25.5% through another network | holds | attacked in 40 small steps: fooled on 99.7% | does not hold |
| Noise and L1 decay do not do the same | sections 5 and 6 | fooled on 100.0, 100.0, 98.5%; plain digits wrong 1.56, 1.41, 1.85%, trained on attacks 1.36% | holds |  | not tested |
| Linear models cannot learn to resist | sections 6 and 10 | softmax trained on attacks is fooled on 84.3%, maxout on 13.7% | holds |  | not tested |
| RBF networks resist: they are unsure when they are fooled | section 7 | fooled on 67.3%, 0.0% sure; 70.7% sure on plain digits | holds | the surest wrong answer within reach: 47.7% sure | does not hold |
| Averaging many networks does not help | section 9 | 100.0% and 100.0% | holds |  | not tested |
| Pure noise is taken for a digit | appendix | 98.8%, 95.0%, 0.0% | holds |  | not tested |
| Learning to model the pictures themselves does not help | section 9 |  | not tested |  | not tested |
| The attack works on photos, against convolutional networks | section 4; its figure 1 |  | not tested |  | not tested |

## Use it

- **Your own network.** `fast_sign(network, pictures, answers, eps)` is the attack, and
  `small_steps` the stronger one. Both need only the slope of the loss at each pixel, which every
  deep learning library gives.
- **Never judge a defence by the one-step attack.** A network trained on it looks safe against it,
  and is not. Try small steps, and examples made on another network.
- **Know how far is far.** On digits a pixel may move by 0.25 and people still read them. On clothes
  0.1 is already much.
- **Expect to pay.** Training on attacks made this network better on digits, but worse on clothes.
- **Cite the paper** for the idea: Goodfellow, Shlens and Szegedy, *Explaining and Harnessing
  Adversarial Examples*, ICLR 2015. Cite this notebook for the check.

*Data: [MNIST](https://ossci-datasets.s3.amazonaws.com/mnist/) of LeCun, Cortes and Burges, and
[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) of Zalando Research.*
