# Federated Averaging, rebuilt

*Communication-Efficient Learning of Deep Networks from Decentralized Data* (McMahan, Moore, Ramage,
Hampson and Agüera y Arcas, AISTATS 2017, [arXiv:1602.05629](https://arxiv.org/abs/1602.05629)).

Photos and messages on phones would teach a network a lot, but people do not want to send them
anywhere. So send the network to the phones. Each phone teaches its copy a little on its own data,
and the server takes the average of the copies. This is where the words *federated learning* come
from.

What costs time here is not computing but sending. So the paper counts rounds, and the question is
how much work a phone can do between two rounds before the average stops making sense.

## A hundred clients

The digits are dealt out to 100 clients, 600 to each. Once at random, and once in the hardest way:
sorted by digit and cut up, so that most clients have only ever seen two different digits.

## A hundred clients

<sub>**kind** python</sub>

```python
# @name A hundred clients
# @fetch digits_train https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz
# @fetch digits_train_labels https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz
# @fetch digits_test https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz
# @fetch digits_test_labels https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz
import gzip

import numpy as np
import pandas as pd

CLIENTS, EACH = 100, 600


def read(images, labels):
    """Pictures of 28 by 28 points, from 0, black, to 1."""
    points, names = (
        np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8, offset=header)
        for path, header in ((images, 16), (labels, 8))
    )
    return (points.reshape(-1, 784) / 255).astype(np.float32), names.astype(np.int64)


digits, names = read(digits_train, digits_train_labels)
test_digits, test_names = read(digits_test, digits_test_labels)


def dealt(how, seed=0):
    """Which digits each client holds. Mixed: any. Split: two runs of 300 from the digits in order,
    so that most clients know two digits only."""
    rng = np.random.default_rng(seed)
    if how == "mixed":
        return rng.permutation(len(digits)).reshape(CLIENTS, EACH)
    in_order = np.argsort(names, kind="stable").reshape(2 * CLIENTS, EACH // 2)
    return in_order[rng.permutation(2 * CLIENTS)].reshape(CLIENTS, EACH)


holds = {how: dealt(how) for how in ("mixed", "split")}
pd.DataFrame(
    [
        {"digits are": how, "different digits a client has": n, "clients": int(count)}
        for how, held in holds.items()
        for n, count in zip(
            *np.unique([len(np.unique(names[one])) for one in held], return_counts=True),
            strict=True,
        )
    ]
)
```

**Output**

| digits are | different digits a client has | clients |
| --- | --- | --- |
| mixed | 10 | 100 |
| split | 1 | 5 |
| split | 2 | 89 |
| split | 3 | 6 |

## Learning on a client, and averaging

<sub>**kind** python</sub>

```python
# @name Learning on a client, and averaging
import numba as nb

SIZES = (784, 200, 200, 10)


def fresh(seed):
    """Two layers of 200 units, 199,210 numbers in all, in one array."""
    rng, parts = np.random.default_rng(seed), []
    for a, b in zip(SIZES[:-1], SIZES[1:], strict=True):
        reach = (6 / (a + b)) ** 0.5
        parts += [rng.uniform(-reach, reach, a * b), np.zeros(b)]
    return np.concatenate(parts).astype(np.float32)


@nb.njit(fastmath=True)
def layers(net):
    """Views of one array: for each layer its weights and its shifts."""
    a, b, c, d = SIZES
    one = a * b
    two = one + b + b * c
    three = two + c + c * d
    return (
        net[:one].reshape(a, b),
        net[one : one + b],
        net[one + b : two].reshape(b, c),
        net[two : two + c],
        net[two + c : three].reshape(c, d),
        net[three:],
    )


@nb.njit(fastmath=True)
def ahead(net, picture, h1, h2, out):
    """Most points of a digit are black, and a black point adds nothing."""
    w1, b1, w2, b2, w3, b3 = layers(net)
    h1[:] = b1
    for j in range(len(picture)):
        if picture[j] != 0:
            for k in range(len(h1)):
                h1[k] += picture[j] * w1[j, k]
    h2[:] = b2
    for j in range(len(h1)):
        h1[j] = max(h1[j], np.float32(0))
        if h1[j] != 0:
            for k in range(len(h2)):
                h2[k] += h1[j] * w2[j, k]
    out[:] = b3
    for j in range(len(h2)):
        h2[j] = max(h2[j], np.float32(0))
        for k in range(len(out)):
            out[k] += h2[j] * w3[j, k]
    top = out.max()
    total = np.float32(0)
    for k in range(len(out)):
        out[k] = np.exp(out[k] - top)
        total += out[k]
    out /= total


@nb.njit(fastmath=True)
def step(net, pictures, labels, some, size):
    """One step down the slope of the average loss over a batch."""
    w1, b1, w2, b2, w3, b3 = layers(net)
    many = len(some)
    h1, d1 = np.empty((many, SIZES[1]), np.float32), np.empty((many, SIZES[1]), np.float32)
    h2, d2 = np.empty((many, SIZES[2]), np.float32), np.empty((many, SIZES[2]), np.float32)
    d3 = np.empty((many, SIZES[3]), np.float32)
    for i in range(many):
        ahead(net, pictures[some[i]], h1[i], h2[i], d3[i])
        d3[i, labels[some[i]]] -= np.float32(1)
        for j in range(SIZES[2]):
            total = np.float32(0)
            if h2[i, j] > 0:
                for k in range(SIZES[3]):
                    total += w3[j, k] * d3[i, k]
            d2[i, j] = total
        for j in range(SIZES[1]):
            total = np.float32(0)
            if h1[i, j] > 0:
                for k in range(SIZES[2]):
                    total += w2[j, k] * d2[i, k]
            d1[i, j] = total
    move = np.float32(size / many)
    for i in range(many):
        picture = pictures[some[i]]
        for j in range(SIZES[0]):
            if picture[j] != 0:
                by = move * picture[j]
                for k in range(SIZES[1]):
                    w1[j, k] -= by * d1[i, k]
        for j in range(SIZES[1]):
            if h1[i, j] != 0:
                by = move * h1[i, j]
                for k in range(SIZES[2]):
                    w2[j, k] -= by * d2[i, k]
        for j in range(SIZES[2]):
            by = move * h2[i, j]
            for k in range(SIZES[3]):
                w3[j, k] -= by * d3[i, k]
        b1 -= move * d1[i]
        b2 -= move * d2[i]
        b3 -= move * d3[i]


@nb.njit(fastmath=True, parallel=True)
def at_clients(net, pictures, labels, orders, batch, size):
    """Each client begins from the same network and goes through its own digits, in the orders given
    (client, pass, digit). The average of what they end with."""
    many, passes, each = orders.shape
    ends = np.empty((many, len(net)), np.float32)
    for c in nb.prange(many):
        ends[c] = net
        for p in range(passes):
            for begin in range(0, each, batch):
                step(ends[c], pictures, labels, orders[c, p, begin : begin + batch], size)
    average = np.zeros(len(net), np.float32)
    for c in range(many):
        average += ends[c] / np.float32(many)
    return average


@nb.njit(fastmath=True, parallel=True)
def judged(net, pictures, labels):
    """The average loss, and the share read right."""
    many = len(pictures)
    lost, right = np.zeros(many), np.zeros(many)
    for i in nb.prange(many):
        h1, h2 = np.empty(SIZES[1], np.float32), np.empty(SIZES[2], np.float32)
        out = np.empty(SIZES[3], np.float32)
        ahead(net, pictures[i], h1, h2, out)
        lost[i] = -np.log(max(out[labels[i]], np.float32(1e-30)))
        right[i] = out.argmax() == labels[i]
    return lost.mean(), right.mean()


lost, right = judged(fresh(0), test_digits, test_names)
pd.DataFrame(
    {"numbers in the network": [len(fresh(0))], "loss": [lost], "right by chance": [right]}
)
```

**Output**

| numbers in the network | loss | right by chance |
| --- | --- | --- |
| 199210 | 2.349 | 0.068 |

## Can one average networks at all?

Two networks learn from different digits, and then every number in one is averaged with the same
number in the other. There is no reason why that should give a network that works, and from two
different starts it does not.

## The average of two networks

<sub>**kind** python</sub>

```python
# @name The average of two networks
SHARES = np.linspace(-0.2, 1.2, 29)


def taught_alone(net, mine, rng, passes=20):
    """A copy that learns from 600 digits only: batches of 50, steps of 0.1, as in the paper."""
    order = np.stack([[rng.permutation(mine) for _ in range(passes)]])
    return at_clients(net, digits, names, order, 50, 0.1)


mix_rows = []
for pair in range(3):
    rng = np.random.default_rng(pair)
    first, second = rng.permutation(len(digits))[:1200].reshape(2, 600)
    for start in ("their own", "the same"):
        other = fresh(10 * pair + (start == "their own"))
        one = taught_alone(fresh(10 * pair), first, rng)
        two = taught_alone(other, second, rng)
        for share in SHARES.astype(np.float32):
            loss, _ = judged(share * one + (1 - share) * two, digits, names)
            mix_rows.append({"start from": start, "pair": pair, "share": share, "loss": loss})
mixes = pd.DataFrame(mix_rows)
mixes["share"] = mixes["share"].round(2)
mixes[mixes["share"].isin([0, 0.5, 1])].pivot_table(
    index=["start from", "pair"], columns="share", values="loss"
).reset_index()
```

**Output**

| start from | pair | -0.0 | 0.5 | 1.0 |
| --- | --- | --- | --- | --- |
| the same | 0 | 0.4795 | 0.4067 | 0.4416 |
| the same | 1 | 0.446 | 0.3956 | 0.472 |
| the same | 2 | 0.4731 | 0.4006 | 0.4446 |
| their own | 0 | 0.4698 | 1.21 | 0.4433 |
| their own | 1 | 0.4489 | 1.201 | 0.4808 |
| their own | 2 | 0.4704 | 1.084 | 0.4417 |

```text title="stderr"
/root/.cache/uv/environments-v2/record-e0544366f5db7644/lib/python3.14/site-packages/strata/notebook/serializer.py:992: UserWarning: The DataFrame has column names of mixed type. They will be converted to strings and not roundtrip correctly.
  table = pa.Table.from_pandas(value)
```

## Between two networks

<sub>**kind** python</sub>

```python
# @name Between two networks
import matplotlib.pyplot as plt


def draw_mixes():
    plt.style.use("strata")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    titles = {"their own": "Each from its own start", "the same": "Both from the same start"}
    for axis, (start, title) in zip(axes, titles.items(), strict=True):
        for pair, some in mixes[mixes["start from"] == start].groupby("pair"):
            axis.plot(some["share"], some["loss"], "o-", ms=3, label=f"pair {pair + 1}")
        for end in (0, 1):
            axis.axvline(end, color="0.7", lw=1, ls="--")
        axis.set(
            title=title,
            xlabel="share of the first network",
        )
    axes[0].set_ylabel("loss on all the digits")
    axes[1].legend()
    return fig


draw_mixes()
```

![cell output](results/1.png)

## Rounds

In each round 10 clients are drawn. They get the server's network, go through their own digits a
number of times, and send their copies back. The count is of rounds until 97 of 100 digits it has
not seen are read right. For every setting several sizes of step are tried and the best one counts.

## Rounds of averaging

<sub>**kind** python</sub>

```python
# @name Rounds of averaging
from itertools import count

TARGET = 0.97


def rounds_of(how, taking, passes, batch, size, seed=0, push=0.0):
    """One network after the other, as the server holds them. With a push, the server goes on a
    little in the direction of the rounds before."""
    rng = np.random.default_rng(seed)
    net, going = fresh(seed), np.zeros(len(fresh(seed)), np.float32)
    for _ in count():
        who = rng.choice(CLIENTS, taking, replace=False)
        orders = np.stack([[rng.permutation(holds[how][c]) for _ in range(passes)] for c in who])
        average = at_clients(net, digits, names, orders, batch, size)
        going = np.float32(push) * going + (average - net)
        net = net + going
        yield net


def curve(limit, *settings, until=1.0, **more):
    """The share of test digits read right after each round, until it is enough or the limit."""
    shares = []
    for net in rounds_of(*settings, **more):
        shares.append(judged(net, test_digits, test_names)[1])
        if shares[-1] >= until or len(shares) >= limit:
            return np.array(shares)


def reached(shares, target=TARGET):
    """The round at which the best share so far crosses the target, in between two rounds."""
    best = np.maximum.accumulate(shares)
    if best[-1] < target:
        return np.inf
    after = int((best >= target).argmax())
    before = best[after - 1] if after else 0.0
    return after + (target - before) / (best[after] - before)


SIZES_TRIED = tuple(round(10 ** (n / 3 - 2), 3) for n in range(8))  # 0.01, 0.022, ... 2.154


def quickest(limit, how, taking, passes, batch, first, **more):
    """From a first size of step, tries the next larger and smaller ones for as long as they reach
    the target in fewer rounds. Gives the rounds, and the size that took them."""
    found = {}

    def tried(at):
        if at not in found and 0 <= at < len(SIZES_TRIED):
            most = min([limit, *(int(np.ceil(r)) for r in found.values() if np.isfinite(r))])
            shares = curve(most, how, taking, passes, batch, SIZES_TRIED[at], until=TARGET, **more)
            found[at] = reached(shares)
        return found.get(at, np.inf)

    best = SIZES_TRIED.index(first)
    tried(best)
    for way in (1, -1):
        while tried(best + way) < found[best]:
            best += way
    return found[best], SIZES_TRIED[best]
```

## Rounds to read 97 of 100 digits right

<sub>**kind** python</sub>

```python
# @name Rounds to read 97 of 100 digits right
# @timeout 14400
# The paper's table of settings with 10 clients a round. A client goes through its 600 digits a
# number of times, in batches of 10 or 50 or all at once. All at once, once, is one plain step per
# round: nothing is gained by sending the networks around. The first size of step to try was found
# beforehand; if a neighbor does better, that is taken.
PAPER_ROUNDS = {  # mixed and split, from its table 4
    (1, 600): (1468, 1817),
    (10, 600): (156, 1100),
    (1, 50): (144, 1183),
    (1, 10): (92, 831),
    (10, 50): (45, 881),
    (10, 10): (34, 497),
}
FIRST_SIZES = {
    (1, 600): 1.0,
    (10, 600): 0.215,
    (1, 50): 0.464,
    (1, 10): 0.215,
    (10, 50): 0.215,
    (10, 10): 0.1,
}
MOST_ROUNDS = 3000
rows = []
for how in holds:
    for (passes, batch), first in FIRST_SIZES.items():
        needed, size = quickest(MOST_ROUNDS, how, 10, passes, batch, first)
        rows.append(
            {
                "digits": how,
                "passes": passes,
                "batch": "all" if batch == EACH else str(batch),
                "steps a round": passes * EACH // batch,
                "best step size": size,
                "rounds": needed,
                "the paper": PAPER_ROUNDS[passes, batch][how == "split"],
            }
        )
setting_runs = pd.DataFrame(rows)
plain = setting_runs[setting_runs["steps a round"] == 1].set_index("digits")["rounds"]
setting_runs["times fewer"] = setting_runs["digits"].map(plain) / setting_runs["rounds"]
setting_runs
```

**Output**

| digits | passes | batch | steps a round | best step size | rounds | the paper | times fewer |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mixed | 1 | all | 1 | 0.464 | 518.2 | 1468 | 1 |
| mixed | 10 | all | 10 | 0.464 | 71.45 | 156 | 7.252 |
| mixed | 1 | 50 | 12 | 0.464 | 50.62 | 144 | 10.24 |
| mixed | 1 | 10 | 60 | 0.215 | 36.42 | 92 | 14.23 |
| mixed | 10 | 50 | 120 | 0.464 | 21.2 | 45 | 24.44 |
| mixed | 10 | 10 | 600 | 0.215 | 18.11 | 34 | 28.62 |
| split | 1 | all | 1 | 0.464 | 538.7 | 1817 | 1 |
| split | 10 | all | 10 | 0.215 | 440.5 | 1100 | 1.223 |
| split | 1 | 50 | 12 | 0.215 | 330.5 | 1183 | 1.63 |
| split | 1 | 10 | 60 | 0.215 | 175 | 831 | 3.079 |
| split | 10 | 50 | 120 | 0.215 | 202 | 881 | 2.667 |
| split | 10 | 10 | 600 | 0.215 | 129.7 | 497 | 4.155 |

## More clients, and a stronger rival

## More clients a round, or fewer

<sub>**kind** python</sub>

```python
# @name More clients a round, or fewer
# @timeout 14400
# One pass over a client's digits, as in the paper's table for this network, with the digits all at
# once or in batches of 10. Each step size is the one that was best with 10 clients, or a neighbor.
best_sizes = {
    (run["digits"], run["passes"], run["batch"]): run["best step size"]
    for run in setting_runs.to_dict("records")
}
rows = []
for how, batch, most in (("mixed", EACH, 3000), ("mixed", 10, 1000), ("split", 10, 5000)):
    at_10 = best_sizes[how, 1, "all" if batch == EACH else str(batch)]
    for taking in (1, 10, 50):
        needed, size = quickest(most, how, taking, 1, batch, at_10)
        rows.append(
            {
                "digits": how,
                "batch": "all" if batch == EACH else str(batch),
                "clients a round": taking,
                "best step size": size,
                "rounds": needed,
            }
        )
client_runs = pd.DataFrame(rows)
client_runs.pivot(
    index=["digits", "batch"], columns="clients a round", values="rounds"
).reset_index()
```

**Output**

| digits | batch | 1 | 10 | 50 |
| --- | --- | --- | --- | --- |
| mixed | 10 | 139.4 | 36.42 | 31.89 |
| mixed | all | 502 | 518.2 | 480 |
| split | 10 | 1053 | 175 | 143.7 |

## Where it ends, and a push for the plain way

<sub>**kind** python</sub>

```python
# @name Where it ends, and a push for the plain way
# @timeout 14400
# First: many more rounds than the target takes, from two starts, for one plain step a round and for
# averaging at its best setting. Second: one plain step a round, but the server keeps going a little
# in the direction of the rounds before, with the usual 0.9. Others showed that this helps when
# clients differ; does averaging still need far fewer rounds?
LONG = {(1, EACH): 4000, (10, 10): 400}
ends = {}
for (passes, batch), limit in LONG.items():
    size = best_sizes["mixed", passes, "all" if batch == EACH else str(batch)]
    for start in range(2):
        ends[passes, start] = curve(limit, "mixed", 10, passes, batch, size, seed=start)
end_table = pd.DataFrame(
    [
        {
            "passes": passes,
            "start": start,
            "rounds": len(shares),
            "best share read right": shares.max(),
        }
        for (passes, start), shares in ends.items()
    ]
)
pushed = {
    how: quickest(MOST_ROUNDS, how, 10, 1, EACH, 0.1 if how == "mixed" else 0.046, push=0.9)
    for how in holds
}
print(
    {
        how: f"with a push {needed:.0f} rounds, steps of {size}"
        for how, (needed, size) in pushed.items()
    }
)
end_table
```

**Output**

| passes | start | rounds | best share read right |
| --- | --- | --- | --- |
| 1 | 0 | 4000 | 0.9802 |
| 1 | 1 | 4000 | 0.9787 |
| 10 | 0 | 400 | 0.985 |
| 10 | 1 | 400 | 0.9844 |

```text title="stdout"
{'mixed': 'with a push 151 rounds, steps of 0.215', 'split': 'with a push 208 rounds, steps of 0.215'}
```

## More work between rounds, fewer rounds

<sub>**kind** python</sub>

```python
# @name More work between rounds, fewer rounds
def draw_rounds():
    plt.style.use("strata")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    for axis, how in zip(axes, holds, strict=True):
        some = setting_runs[setting_runs["digits"] == how].sort_values("steps a round")
        axis.loglog(some["steps a round"], some["rounds"], "o-", color="#3b82f6", label="here")
        axis.loglog(
            some["steps a round"], some["the paper"], "s--", color="0.55", label="the paper"
        )
        needed, _ = pushed[how]
        axis.axhline(needed, color="#c2410c", lw=1.5, ls=":", label="one step a round, with a push")
        axis.set(title=f"Digits {how}", xlabel="steps a client takes in a round")
    axes[0].set_ylabel("rounds to 97%")
    axes[0].legend()
    return fig


draw_rounds()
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


every_search = [*setting_runs["rounds"], *client_runs["rounds"], *(r for r, _ in pushed.values())]
if not np.isfinite(every_search).all():
    raise ValueError("a search for the step size never read 97 of 100 digits right")

middle = mixes[mixes["share"].isin([0, 0.5, 1])].pivot_table(
    index=["start from", "pair"], columns="share", values="loss"
)
parents = middle[[0, 1]]
needed = setting_runs.set_index(["digits", "passes", "batch"])["rounds"]
ONE_STEP, MOST_WORK = (1, "all"), (10, "10")
fewer = {
    how: (needed[(how, *ONE_STEP)] / needed[how].drop(ONE_STEP)).sort_values(ascending=False)
    for how in holds
}
goes_with = {
    how: some["steps a round"].rank().corr(some["rounds"].rank())
    for how, some in setting_runs.groupby("digits")
}
by_clients = client_runs.set_index(["digits", "batch", "clients a round"])["rounds"]
at_end = end_table.groupby("passes")["best share read right"].mean()


def from_one_to_ten(how, batch):
    return by_clients[how, batch, 1] / by_clients[how, batch, 10]


claims = pd.DataFrame(
    [
        (
            "The average of two networks works if they begin from the same start, and only then",
            "loss half-way, next to the better and the worse of the two: "
            + "; ".join(
                f"{start} start {middle.loc[start, 0.5].mean():.2f}, "
                f"{parents.loc[start].min(axis=1).mean():.2f} and "
                f"{parents.loc[start].max(axis=1).mean():.2f}"
                for start in ("the same", "their own")
            ),
            word(
                [
                    (middle.loc["the same", 0.5] < parents.loc["the same"].min(axis=1)).all(),
                    (middle.loc["their own", 0.5] > parents.loc["their own"].max(axis=1)).all(),
                ]
            ),
        ),
        (
            "It needs 10 to 100 times fewer rounds than one step per round",
            f"digits mixed: {needed[('mixed', *ONE_STEP)]:.0f} rounds with one step, "
            f"{needed['mixed'].min():.0f} at best, {fewer['mixed'].max():.0f} times fewer",
            word([fewer["mixed"].max() >= 10]),
        ),
        (
            "It also works when the clients hold different data",
            f"digits split: {needed[('split', *ONE_STEP)]:.0f} rounds with one step; the settings "
            f"need {fewer['split'].min():.1f} to {fewer['split'].max():.1f} times fewer",
            word([fewer["split"].min() > 1, fewer["split"].max() >= 2]),
        ),
        (
            "The more a client works between rounds, the fewer rounds",
            "rank correlation of steps a round and rounds: "
            + ", ".join(f"{goes_with[how]:.2f} ({how})" for how in holds),
            word(goes_with[how] <= -0.8 for how in holds),
        ),
        (
            "More clients a round help with small batches, and little with whole ones",
            "times fewer rounds with 10 clients than with 1: batches of 10 "
            f"{from_one_to_ten('mixed', '10'):.1f} (mixed) and "
            f"{from_one_to_ten('split', '10'):.1f} (split), whole ones "
            f"{from_one_to_ten('mixed', 'all'):.1f}",
            word(
                [
                    from_one_to_ten("mixed", "10") >= 2,
                    from_one_to_ten("split", "10") >= 2,
                    from_one_to_ten("mixed", "all") < 1.5,
                ]
            ),
        ),
        (
            "It ends at a higher accuracy than one step per round",
            f"digits mixed, read right at best: {at_end[10]:.2%} and {at_end[1]:.2%}",
            word([at_end[10] >= at_end[1] + 0.001]),
        ),
        (
            "Too much work between rounds can make it stall or fall apart",
            "the paper saw it with a network for text",
            "not tested",
        ),
        (
            "On text split by speaker it does even better than on mixed text",
            "no text here",
            "not tested",
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
```

**Output**

| the paper says | here | verdict |
| --- | --- | --- |
| The average of two networks works if they begin from the same start, and only then | loss half-way, next to the better and the worse of the two: the same start 0.40, 0.44 and 0.47; their own start 1.17, 0.44 and 0.47 | holds |
| It needs 10 to 100 times fewer rounds than one step per round | digits mixed: 518 rounds with one step, 18 at best, 29 times fewer | holds |
| It also works when the clients hold different data | digits split: 539 rounds with one step; the settings need 1.2 to 4.2 times fewer | holds |
| The more a client works between rounds, the fewer rounds | rank correlation of steps a round and rounds: -1.00 (mixed), -0.94 (split) | holds |
| More clients a round help with small batches, and little with whole ones | times fewer rounds with 10 clients than with 1: batches of 10 3.8 (mixed) and 6.0 (split), whole ones 1.0 | holds |
| It ends at a higher accuracy than one step per round | digits mixed, read right at best: 98.47% and 97.95% | holds |
| Too much work between rounds can make it stall or fall apart | the paper saw it with a network for text | not tested |
| On text split by speaker it does even better than on mixed text | no text here | not tested |

## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. Where this notebook is
not quite like the paper:

- **One network.** The paper's plain network with two layers of 200, on digits. Its convolutional
  network, its photos and its two networks for text are left out.
- **Fewer step sizes.** About three for each setting, each 2.15 times the one before. The paper
  tried 11 to 13 finer ones. So the best number of rounds here may be a little too high.
- **One start for each setting**, as in the paper. A few rounds more or less mean nothing.

A cell that says *not tested* is one where there was nothing simple to add.

## The main claims, tested

<sub>**kind** python</sub>

```python
# @name The main claims, tested
NOTHING = ("", "not tested")
WHERE = (
    "section 2; figure 1",
    "abstract; table 4",
    "abstract; section 3; table 4",
    "section 3; tables 2 and 4",
    "section 3; table 1",
    "section 3; figure 2",
    "section 3; figure 3",
    "section 3; table 2",
)


def next_to_push(how):
    """Against one step a round with a push: what it says, and whether averaging still needs at
    most half as many rounds."""
    rounds, best = pushed[how][0], needed[how].min()
    return f"{rounds:.0f} rounds, averaging {best:.0f} at best", word([best <= rounds / 2])


BEYOND = {}
for n, how in ((1, "mixed"), (2, "split")):
    says, verdict = next_to_push(how)
    BEYOND[n] = f"one step a round, and a server that keeps going: {says}", verdict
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
| The average of two networks works if they begin from the same start, and only then | section 2; figure 1 | loss half-way, next to the better and the worse of the two: the same start 0.40, 0.44 and 0.47; their own start 1.17, 0.44 and 0.47 | holds |  | not tested |
| It needs 10 to 100 times fewer rounds than one step per round | abstract; table 4 | digits mixed: 518 rounds with one step, 18 at best, 29 times fewer | holds | one step a round, and a server that keeps going: 151 rounds, averaging 18 at best | holds |
| It also works when the clients hold different data | abstract; section 3; table 4 | digits split: 539 rounds with one step; the settings need 1.2 to 4.2 times fewer | holds | one step a round, and a server that keeps going: 208 rounds, averaging 130 at best | does not hold |
| The more a client works between rounds, the fewer rounds | section 3; tables 2 and 4 | rank correlation of steps a round and rounds: -1.00 (mixed), -0.94 (split) | holds |  | not tested |
| More clients a round help with small batches, and little with whole ones | section 3; table 1 | times fewer rounds with 10 clients than with 1: batches of 10 3.8 (mixed) and 6.0 (split), whole ones 1.0 | holds |  | not tested |
| It ends at a higher accuracy than one step per round | section 3; figure 2 | digits mixed, read right at best: 98.47% and 97.95% | holds |  | not tested |
| Too much work between rounds can make it stall or fall apart | section 3; figure 3 | the paper saw it with a network for text | not tested |  | not tested |
| On text split by speaker it does even better than on mixed text | section 3; table 2 | no text here | not tested |  | not tested |

## Use it

- **Let clients do more between rounds.** With all kinds of digits at each client, small batches and
  a few passes need up to 29 times fewer rounds, and ten clients in place of one need 4 times fewer.
  With two kinds at each, it is the other way round: 4 times and 6.
- **Tune the step size again** for each setting, and watch for clients whose data differ much.
- **Further on.** [Li and others, 2018](https://arxiv.org/abs/1812.06127) hold the clients back from
  drifting apart. [Li and others, 2019](https://arxiv.org/abs/1907.02189) prove when averaging gets
  there.
- **Averaging is not privacy.** What a client sends can still tell something about its data. The
  paper says so and leaves it for later.
- **Cite the paper** for the idea: McMahan and others, *Communication-Efficient Learning of Deep
  Networks from Decentralized Data*, AISTATS 2017. Cite this notebook for the check.

*Data: MNIST.*
