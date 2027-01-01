# Generative Adversarial Nets, rebuilt

Ian Goodfellow, Jean Pouget-Abadie, Mehdi Mirza, Bing Xu, David Warde-Farley, Sherjil Ozair, Aaron
Courville and Yoshua Bengio, NeurIPS 2014 ([paper](https://arxiv.org/abs/1406.2661)).

How do you teach a network to make things that look real? Let it play against a second one that
tries to tell real from made. When the second can no longer say, the first is done. The idea of this
paper was behind most made faces and pictures for years after it.

This notebook writes the game out in JAX. First it plays where the truth can be counted, for points
on a line and in a plane. Then it plays for handwritten digits, with the settings that the authors
published.

**What came out**

- **The game works for points, up to a closer look.** Compared 1,000 at a time, the made points are
  at most twice as far from real ones as real ones are from each other, in ten of ten games. At
  5,000 a small difference shows, and only four of the ten pass.
- **The judge ends up saying one half to everything.** That does not mean that nothing is left to
  see. For points in a plane, a new judge taught from nothing tells real from made 52 to 58% of the
  time.
- **The judge is not near its best on the way,** which the paper's proof needs. On a line the best
  judge can be counted, and the correlation with it stays below 0.5 in the second half. By then
  there is little left to find, and the judge is off by about 0.02.
- **The goal matters, but less than we asked for.** Raising log D gives slopes about 7 times as
  strong early on, and our mark, set before, was 10. With the other goal the score never rose, in
  two games out of two.
- **The digits score lower than the paper's:** 164 after 40,000 rounds, where the paper has 225.
  Played three times as long outside the notebook it gets 187, and is still rising slowly. How long
  the authors played is not known.
- **One of three games falls apart.** With the authors' settings, one start ends up making the same
  few dots whatever the noise. The paper warns of this for a maker that learns too often, but here
  both learn equally often.
- **It does not copy.** Its digits are farther from the nearest digit it learned from than new real
  ones are.
- **In the games that work it makes all ten digits** *(not in the paper)*, though too many ones, and
  no digit less than 5.6% of the time.
- **A maker that takes 20 steps for each of the judge's** makes one thing again and again, as the
  paper warns. But so does a game that stops after as few steps of the judge, so this says little.
- **The score is a poor one** *(not in the paper)*. A list of 1,000 averages of digits scores 284,
  and real digits 246. [Theis and others](https://arxiv.org/abs/1511.01844) showed this in 2016.

Not tested: faces, which are not public, and small photos, for which the paper gives no number.

Press **Run All**. The first run downloads 12 MB. The rest takes about 40 minutes on four cores.

## The game

One network, the **maker**, turns random noise into something. Another, the **judge**, is shown real
things and made ones, and says how likely each is to be real. The judge learns to tell them apart,
and the maker learns to be taken for real. Nobody ever tells the maker what a real thing looks like.
All it gets is the slope of the judge's answer.

As written, the maker lowers $\log(1 - D)$, where $D$ is what the judge says of a made thing. The
paper has it raise $\log D$ in place of that, which asks for the same but pushes harder while the
judge still sees through everything.

## The game

<sub>**kind** python</sub>

```python
# @name The game
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class Rules(NamedTuple):
    """How the two play. In each round the judge moves once, and the maker `maker_turns` times."""

    noise: int  # how many random numbers the maker starts from
    rounds: int
    batch: int
    rate: float
    goal: str = "raise log D"  # or "lower log(1 - D)", as the game is written
    maker_turns: int = 1
    pieces: int = 1  # each of the judge's units is the largest of so many
    drops: tuple[float, float] = (0.0, 0.0)  # share left out of what the judge sees, and thinks
    pictures: bool = False  # keep what is made between 0 and 1
    # Learn as in the authors' code, with momentum, and both move at once. If not, with Adam, and
    # the maker moves after the judge, as the paper writes it.
    momentum: bool = False


GOALS = ("raise log D", "lower log(1 - D)")
# For points on a line and in a plane, and, from the authors' code, for digits.
POINTS = Rules(noise=8, rounds=8000, batch=512, rate=0.001)
DIGITS = Rules(
    noise=100,
    rounds=40000,
    batch=100,
    rate=0.1,
    pieces=5,
    drops=(0.2, 0.5),
    pictures=True,
    momentum=True,
)
SHORT = DIGITS._replace(rounds=DIGITS.rounds // 4)


def through(net, x):
    for n, (weights, bias) in enumerate(net):
        x = x @ weights + bias
        if n < len(net) - 1:
            x = jax.nn.relu(x)
    return x


def make(rules, maker, key, count):
    """New things, from nothing but noise."""
    noise = jax.random.uniform(key, (count, rules.noise), minval=-(3**0.5), maxval=3**0.5)
    made = through(maker, noise)
    return jax.nn.sigmoid(made) if rules.pictures else made


def judge(rules, net, x, key=None):
    """How likely x is to be real, as a score before it is squeezed to between 0 and 1. With a
    key, some numbers are left out at random."""
    for n, (weights, bias) in enumerate(net):
        drop = rules.drops[min(n, 1)]
        if drop and key is not None:
            kept = jax.random.bernoulli(jax.random.fold_in(key, n), 1 - drop, x.shape)
            x = jnp.where(kept, x / (1 - drop), 0)
        x = x @ weights + bias
        if n < len(net) - 1:
            if rules.pieces > 1:
                x = x.reshape(len(x), -1, rules.pieces).max(axis=2)
            else:
                x = jax.nn.leaky_relu(x, 0.2)
    return x[:, 0]


def judge_loss(rules, net, real, made, key):
    one, other = jax.random.split(key)
    missed = jax.nn.softplus(-judge(rules, net, real, one)).mean()
    return (missed + jax.nn.softplus(judge(rules, net, made, other)).mean()) / 2


def maker_loss(rules, goal, maker, net, key):
    noise, dropped = jax.random.split(key)
    score = judge(rules, net, make(rules, maker, noise, rules.batch), dropped)
    if goal == GOALS[0]:
        return jax.nn.softplus(-score).mean()
    return -jax.nn.softplus(score).mean()


def adam(state, slope, rate, first=0.5, second=0.999):
    net, m, v, t = state
    t = t + 1
    m = jax.tree.map(lambda a, g: first * a + (1 - first) * g, m, slope)
    v = jax.tree.map(lambda a, g: second * a + (1 - second) * g**2, v, slope)
    net = jax.tree.map(
        lambda w, a, b: w - rate * (a / (1 - first**t)) / (jnp.sqrt(b / (1 - second**t)) + 1e-8),
        net,
        m,
        v,
    )
    return net, m, v, t


def momentum(state, slope, rate, keep):
    net, m, v, t = state
    m = jax.tree.map(lambda a, g: keep * a - rate * g, m, slope)
    return jax.tree.map(jnp.add, net, m), m, v, t + 1


def ready(net):
    still = jax.tree.map(jnp.zeros_like, net)
    return net, still, still, 0.0


def size(slope):
    return jnp.sqrt(sum((g**2).sum() for g in jax.tree.leaves(slope)))


@partial(jax.jit, static_argnames=("rules", "looks"))
def play(rules, maker, net, real, key, looks=20):
    """Play the whole game, and keep both players at evenly spaced looks. Also gives, for each
    round, how large the maker's slope is, and how large it would be with the other goal."""

    other_goal = GOALS[1 - GOALS.index(rules.goal)]

    def move(state, slope, n_round):
        if rules.momentum:
            # The authors' schedule: it goes by the round, however long the game is.
            keep = 0.5 + 0.2 * jnp.minimum(n_round / 125_000, 1)
            return momentum(state, slope, rules.rate * jnp.exp(-4e-6 * n_round), keep)
        return adam(state, slope, rules.rate * 0.01 ** (n_round / rules.rounds))

    def turn(state, now):
        (maker, judges), (n_round, key) = state, now
        pick, noise, dropped = jax.random.split(key, 3)
        some = real[jax.random.randint(pick, (rules.batch,), 0, len(real))]
        made = make(rules, maker[0], noise, rules.batch)
        slope = jax.grad(partial(judge_loss, rules))(judges[0], some, made, dropped)
        facing, judges = judges[0], move(judges, slope, n_round)
        if not rules.momentum:
            facing = judges[0]
        for n in range(rules.maker_turns):
            seed = jax.random.fold_in(key, n)
            slope = jax.grad(partial(maker_loss, rules, rules.goal))(maker[0], facing, seed)
            maker, before = move(maker, slope, n_round), maker
        # What the slope would be with the other goal, for the first 1,000 rounds.
        other = jax.lax.cond(
            n_round < 1000,
            lambda: size(jax.grad(partial(maker_loss, rules, other_goal))(before[0], facing, seed)),
            lambda: jnp.nan,
        )
        return (maker, judges), jnp.array([size(slope), other])

    def between(state, some):
        state, sizes = jax.lax.scan(turn, state, some)
        return state, (state[0][0], state[1][0], sizes)

    order = jnp.arange(rules.rounds).reshape(looks, -1)
    keys = jax.random.split(key, order.shape)
    return jax.lax.scan(between, (ready(maker), ready(net)), (order, keys))[1]
```

### Where the truth is known

The paper draws its idea on a line but gives no numbers for it. So here are two sets of points
whose spread is known: two hills on a line, and two moons in a plane. Each game is played from five
starts.

*Times as far as real from real* is the energy distance from made points to real ones, divided by
the one between two sets of real points. One is perfect. It is taken with 1,000 points at a time and
with 5,000, since a small difference only shows among many. The *fresh judge* is a new one, taught
from nothing after the game is over. If it is right half of the time, there is nothing left to see.

## Points whose spread is known

<sub>**kind** python</sub>

```python
# @name Points whose spread is known
def hills(key, count):
    """One number each: a low wide hill and a high narrow one."""
    which, noise = jax.random.split(key)
    left = jax.random.bernoulli(which, 0.6, (count,))
    z = jax.random.normal(noise, (count,))
    return jnp.where(left, -2 + z, 2 + 0.5 * z)[:, None]


def moons(key, count):
    """Two numbers each: two half circles that reach into each other, with some noise."""
    which, where, noise = jax.random.split(key, 3)
    up = jax.random.bernoulli(which, 0.5, (count,))
    turn = jnp.pi * jax.random.uniform(where, (count,))
    x = jnp.where(up, jnp.cos(turn), 1 - jnp.cos(turn))
    y = jnp.where(up, jnp.sin(turn), 0.5 - jnp.sin(turn))
    return jnp.stack([x, y], axis=1) + 0.1 * jax.random.normal(noise, (count, 2))


def apart(one, other):
    """The energy distance between two sets of points: zero only for the same spread."""

    def mean(a, b):
        return jnp.sqrt(((a[:, None] - b[None]) ** 2).sum(axis=-1) + 1e-12).mean()

    return 2 * mean(one, other) - mean(one, one) - mean(other, other)


def small_layers(key, sizes):
    """The weights of a network before it has learned, drawn as He and others do."""
    keys = jax.random.split(key, len(sizes) - 1)
    pairs = zip(keys, sizes[:-1], sizes[1:], strict=True)
    return [(jax.random.normal(k, (i, o)) * jnp.sqrt(2 / i), jnp.zeros(o)) for k, i, o in pairs]


def points_game(rules, shape, width, key):
    """One game from its own start: two layers of 128 for each player."""
    one, other, points, rest = jax.random.split(key, 4)
    players = (
        small_layers(one, (rules.noise, 128, 128, width)),
        small_layers(other, (width, 128, 128, 1)),
    )
    return play(rules, *players, shape(points, 50000), rest)


SHAPES = {"hills": hills, "moons": moons}
STARTS = 5
small_games = {
    name: jax.vmap(partial(points_game, POINTS, shape, width))(
        jax.random.split(jax.random.key(1), STARTS)
    )
    for (name, shape), width in zip(SHAPES.items(), (1, 2), strict=True)
}
```

## Did it find where the points come from?

<sub>**kind** python</sub>

```python
# @name Did it find where the points come from?
@partial(jax.jit, static_argnames=("rules", "shape", "count"))
def farness(rules, shape, maker, key, count):
    """How far made points are from as many real ones, beside how far two sets of real ones are.
    Both are averages over 20 draws. The more points, the smaller a difference shows."""

    def one(key):
        first, second, third = jax.random.split(key, 3)
        real = shape(first, count)
        return apart(real, make(rules, maker, second, count)), apart(real, shape(third, count))

    made, real = jax.lax.map(one, jax.random.split(key, 20))
    return made.mean() / real.mean()


@partial(jax.jit, static_argnames=("rules", "shape", "steps"))
def fresh_judge(rules, shape, maker, key, steps=3000):
    """Teach a judge from nothing on made and real points. How many new ones does it get right?"""

    def both(key):
        one, other = jax.random.split(key)
        return shape(one, 2048), make(rules, maker, other, 2048)

    def step(state, key):
        drawn, dropped = jax.random.split(key)
        slope = jax.grad(partial(judge_loss, rules))(state[0], *both(drawn), dropped)
        return adam(state, slope, 0.001), None

    begin, learn, test = jax.random.split(key, 3)
    sizes = (maker[-1][1].size, 128, 128, 1)
    net = jax.lax.scan(step, ready(small_layers(begin, sizes)), jax.random.split(learn, steps))[0][
        0
    ]
    real, made = jax.lax.map(both, jax.random.split(test, 20))
    right = (judge(rules, net, real.reshape(-1, real.shape[-1])) > 0).mean()
    return 100 * (right + (judge(rules, net, made.reshape(-1, made.shape[-1])) < 0).mean()) / 2


def said(rules, shape, maker, net, key):
    """The judge's average answer to real and to made points, and how far from one half its answers
    are."""
    one, other = jax.random.split(key)
    many = shape(one, 20000), make(rules, maker, other, 20000)
    says = [jax.nn.sigmoid(judge(rules, net, some)) for some in many]
    return [float(some.mean()) for some in says] + [float(abs(jnp.stack(says) - 0.5).mean())]


COUNTS = (1000, 5000)
fits = []
for name, shape in SHAPES.items():
    rules = POINTS
    makers, judges, _ = small_games[name]
    for n in range(STARTS):
        maker, net = (jax.tree.map(lambda w, n=n: w[n, -1], one) for one in (makers, judges))
        key = jax.random.key(100 + n)
        far = {count: float(farness(rules, shape, maker, key, count)) for count in COUNTS}
        to_real, to_made, off = said(rules, shape, maker, net, key)
        fits.append(
            {
                "points": name,
                "start": n + 1,
                "times as far as real, 1,000 points": far[1000],
                "with 5,000": far[5000],
                "says of real": to_real,
                "says of made": to_made,
                "off one half by": off,
                "a fresh judge is right on, %": float(fresh_judge(rules, shape, maker, key)),
            }
        )
fits = pd.DataFrame(fits)
fits.round(2)
```

**Output**

| points | start | times as far as real, 1,000 points | with 5,000 | says of real | says of made | off one half by | a fresh judge is right on, % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hills | 1 | 1.54 | 1.1 | 0.5 | 0.5 | 0.01 | 49.86 |
| hills | 2 | 1.55 | 1.38 | 0.5 | 0.5 | 0.01 | 50.65 |
| hills | 3 | 1.11 | 1.8 | 0.5 | 0.5 | 0.01 | 51.18 |
| hills | 4 | 1.04 | 1.73 | 0.5 | 0.5 | 0.01 | 50.16 |
| hills | 5 | 1.32 | 2.01 | 0.5 | 0.5 | 0.01 | 49.86 |
| moons | 1 | 1.19 | 3.3 | 0.51 | 0.5 | 0.02 | 54.43 |
| moons | 2 | 1.72 | 3.54 | 0.5 | 0.5 | 0.02 | 57.82 |
| moons | 3 | 1.34 | 3.07 | 0.5 | 0.5 | 0.01 | 51.92 |
| moons | 4 | 1.91 | 4.12 | 0.5 | 0.5 | 0.01 | 58.49 |
| moons | 5 | 1.65 | 4.03 | 0.5 | 0.5 | 0.01 | 55.8 |

```text title="stderr"
Arrow serialization of 'key' (PRNGKeyArray) failed (JAX array with PRNGKey dtype cannot be converted to a NumPy array. Use jax.random.key_data(arr) if you wish to extract the underlying integer array.); falling back to pickle. Downstream cells expecting tabular shape will break.
```

### Is the judge near its best?

For each spread of made points there is a best judge, $p / (p + q)$, with $p$ the real points at a
place and $q$ the made ones. The proof in the paper needs the judge to be that good. It is only
given one step for each step of the maker. On a line both can be counted.

## Is the judge near its best on the way?

<sub>**kind** python</sub>

```python
# @name Is the judge near its best on the way?
def hills_density(x):
    """How thick the real points are at x."""
    left = 0.6 * jnp.exp(-((x + 2) ** 2) / 2)
    right = 0.4 * jnp.exp(-(((x - 2) / 0.5) ** 2) / 2) / 0.5
    return (left + right) / jnp.sqrt(2 * jnp.pi)


def near_best(maker, net, bins=100):
    """The judge against the best one, p / (p + q), in 100 bins, each counted by its points."""
    edges = jnp.linspace(-7, 5, bins + 1)
    middle = (edges[1:] + edges[:-1]) / 2
    p = hills_density(middle) * (edges[1] - edges[0])
    made = make(POINTS, maker, jax.random.key(3), 400000)[:, 0]
    q = jnp.histogram(made, edges)[0] / len(made)
    best = p / jnp.maximum(p + q, 1e-12)
    says = jax.nn.sigmoid(judge(POINTS, net, middle[:, None]))
    weight = p + q
    centered = [v - (weight * v).sum() / weight.sum() for v in (best, says)]
    spread = [jnp.sqrt((weight * v**2).sum() / weight.sum()) for v in centered]
    together = (weight * centered[0] * centered[1]).sum() / weight.sum()
    off = (weight * jnp.abs(best - says)).sum() / weight.sum()
    return together / spread[0] / spread[1], spread[0], off


rounds = POINTS.rounds // 20 * np.arange(1, 21)
closeness = jax.lax.map(
    lambda one: jax.lax.map(lambda look: near_best(*look), one), small_games["hills"][:2]
)
nearness = pd.DataFrame(
    {
        "rounds": rounds,
        "correlation": np.median(closeness[0], axis=0),
        "how much the best one varies": np.median(closeness[1], axis=0),
        "how far off": np.median(closeness[2], axis=0),
    }
)
nearness.round(3)
```

**Output**

| rounds | correlation | how much the best one varies | how far off |
| --- | --- | --- | --- |
| 400 | 0.543 | 0.181 | 0.123 |
| 800 | 0.425 | 0.086 | 0.064 |
| 1200 | 0.433 | 0.067 | 0.047 |
| 1600 | 0.247 | 0.045 | 0.05 |
| 2000 | 0.401 | 0.058 | 0.04 |
| 2400 | 0.303 | 0.034 | 0.032 |
| 2800 | 0.446 | 0.034 | 0.024 |
| 3200 | 0.203 | 0.038 | 0.035 |
| 3600 | 0.325 | 0.029 | 0.027 |
| 4000 | 0.408 | 0.033 | 0.02 |
| 4400 | 0.397 | 0.031 | 0.023 |
| 4800 | 0.395 | 0.029 | 0.019 |
| 5200 | 0.483 | 0.029 | 0.019 |
| 5600 | 0.393 | 0.028 | 0.02 |
| 6000 | 0.387 | 0.03 | 0.021 |
| 6400 | 0.435 | 0.03 | 0.021 |
| 6800 | 0.341 | 0.032 | 0.018 |
| 7200 | 0.333 | 0.028 | 0.019 |
| 7600 | 0.396 | 0.032 | 0.021 |
| 8000 | 0.383 | 0.027 | 0.019 |

## Real and made, side by side

<sub>**kind** python</sub>

```python
# @name Real and made, side by side
def draw_small(start=0):
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4), layout="constrained")
    looks = (0, 4, 19)
    line = jnp.linspace(-6, 5, 400)[:, None]
    makers, judges, _ = small_games["hills"]
    for ax, look in zip(axes, looks, strict=False):
        maker, net = (jax.tree.map(lambda w, k=look: w[start, k], one) for one in (makers, judges))
        ax.plot(line, hills_density(line[:, 0]), color="0.3", ls=":", label="real")
        made = make(POINTS, maker, jax.random.key(7), 50000)[:, 0]
        ax.hist(np.asarray(made), 120, (-6, 5), density=True, alpha=0.5, label="made")
        ax.plot(line, jax.nn.sigmoid(judge(POINTS, net, line)), color="C1", label="the judge says")
        ax.set_ylim(0, 1)
        ax.set_title(f"after {(look + 1) * POINTS.rounds // 20:,} rounds")
    maker = jax.tree.map(lambda w: w[start, -1], small_games["moons"][0])
    for some, name in (
        (moons(jax.random.key(8), 1500), "real"),
        (make(POINTS, maker, jax.random.key(9), 1500), "made"),
    ):
        axes[3].plot(some[:, 0], some[:, 1], ".", ms=2, color="0.6" if name == "real" else "C0")
    axes[3].set_title("moons: real gray, made blue")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    return fig


plt.style.use("strata")
draw_small()
```

![cell output](results/1.png)

## Digits

Now the maker turns 100 random numbers into a picture. The paper scores it like this: put a small
round hill on each of 10,000 made pictures, and see how likely new digits are under all the hills
together. It calls the score poor but the best there is.

## The digits

<sub>**kind** python</sub>

```python
# @name The digits
# @fetch digits_train https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz
# @fetch digits_train_labels https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz
# @fetch digits_test https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz
# @fetch digits_test_labels https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz
import gzip


def unpack(file, offset, shape):
    raw = np.frombuffer(gzip.decompress(file.read_bytes()), np.uint8, offset=offset)
    return raw.reshape(shape)


pictures = unpack(digits_train, 16, (-1, 784)).astype(np.float32) / 255
kinds = unpack(digits_train_labels, 8, -1).astype(np.int32)
new_pictures = unpack(digits_test, 16, (-1, 784)).astype(np.float32) / 255
new_kinds = unpack(digits_test_labels, 8, -1).astype(np.int32)
# The last 10,000 are held back, to choose the width of the score's windows.
learned, held = pictures[:50000], pictures[50000:]
```

## Play for digits

<sub>**kind** python</sub>

```python
# @name Play for digits
# @timeout 7200
def beginners(key):
    """Both players as the authors start them. The maker's first pictures are gray on average as
    real ones are."""

    def layers(key, sizes, widest):
        keys = jax.random.split(key, len(sizes))
        return [
            (jax.random.uniform(k, one, minval=-widest, maxval=widest), jnp.zeros(one[1]))
            for k, one in zip(keys, sizes, strict=True)
        ]

    first, second = jax.random.split(key)
    maker = layers(first, ((100, 1200), (1200, 1200), (1200, 784)), 0.05)
    gray = jnp.clip(jnp.array(learned).mean(axis=0), 1e-7, 1 - 1e-7)
    maker[-1] = maker[-1][0], jnp.log(gray / (1 - gray))
    return maker, layers(second, ((784, 1200), (240, 1200), (240, 1)), 0.005)


def play_digits(rules, seed):
    """Play one game. Gives 10,000 of the maker's digits after a tenth, a quarter and all of it,
    and the slopes."""
    first, second = jax.random.split(jax.random.key(seed))
    makers, _, slopes = play(rules, *beginners(first), jnp.array(learned), second)
    made = {}
    for look in (1, 4, 19):
        maker = jax.tree.map(lambda w, look=look: w[look], makers)
        some = make(rules, maker, jax.random.key(1000 + seed), 10000)
        made[(look + 1) * rules.rounds // 20] = np.asarray(some)
    return made, np.asarray(slopes).reshape(-1, 2)


OTHER = SHORT._replace(goal=GOALS[1])
digit_games = {
    "long game": play_digits(DIGITS, 0),
    "second start": play_digits(SHORT, 1),
    "third start": play_digits(SHORT, 2),
    "other goal": play_digits(OTHER, 0),
    "other goal, smaller steps": play_digits(OTHER._replace(rate=0.02), 0),
}
STARTED = ("long game", "second start", "third start")
```

## The paper's score

<sub>**kind** python</sub>

```python
# @name The paper's score
@jax.jit
def windows(made, new, width):
    """The log likelihood of each new picture, under a small round hill on every made one."""
    far = (made**2).sum(axis=1) + (new**2).sum(axis=1)[:, None] - 2 * new @ made.T
    hills_there = jax.nn.logsumexp(-far / (2 * width**2), axis=1) - jnp.log(len(made))
    return hills_there - new.shape[1] / 2 * jnp.log(2 * jnp.pi * width**2)


def window_score(made, new=new_pictures):
    """The average over new digits. The width is the best of 11 on 2,000 digits held back."""
    widths = np.linspace(0.1, 0.35, 11)
    tried = [float(windows(made, held[:2000], width).mean()) for width in widths]
    if not np.isfinite(tried).all():
        return {"score": np.nan, "give or take": np.nan, "width": np.nan}
    best = widths[int(np.argmax(tried))]
    each = np.concatenate([windows(made, some, best) for some in np.array_split(new, 5)])
    return {"score": float(each.mean()), "give or take": float(each.std() / np.sqrt(len(each)))} | {
        "width": float(best)
    }


@jax.jit
def nearest(some, known):
    """For each picture, the distance to the nearest known one, and which one that is."""
    far = (some**2).sum(axis=1)[:, None] + (known**2).sum(axis=1) - 2 * some @ known.T
    return jnp.sqrt(jnp.maximum(far.min(axis=1), 0)), far.argmin(axis=1)
```

## How do they score?

<sub>**kind** python</sub>

```python
# @name How do they score?
scores = pd.DataFrame(
    [
        {"game": game, "rounds": rounds} | window_score(made)
        for game, (by_rounds, _) in digit_games.items()
        for rounds, made in by_rounds.items()
    ]
)
early = pd.DataFrame(
    [
        {"game": game} | dict(zip(GOALS, digit_games[game][1][:1000].mean(axis=0), strict=True))
        for game in STARTED
    ]
)
scores.round(2)
```

**Output**

| game | rounds | score | give or take | width |
| --- | --- | --- | --- | --- |
| long game | 4000 | 0.25 | 1.52 | 0.25 |
| long game | 10000 | 85.54 | 1.54 | 0.22 |
| long game | 40000 | 163.6 | 1.72 | 0.2 |
| second start | 1000 | -53.49 | 1.33 | 0.25 |
| second start | 2500 | -269.1 | 1.14 | 0.32 |
| second start | 10000 | -509.7 | 0.98 | 0.35 |
| third start | 1000 | -57.05 | 1.28 | 0.25 |
| third start | 2500 | -171.7 | 1.43 | 0.3 |
| third start | 10000 | 70.24 | 1.59 | 0.22 |
| other goal | 1000 | -57.82 | 1.23 | 0.25 |
| other goal | 2500 | -61.29 | 1.25 | 0.25 |
| other goal | 10000 | -85.42 | 1.09 | 0.28 |
| other goal, smaller steps | 1000 | -56.08 | 1.18 | 0.25 |
| other goal, smaller steps | 2500 | -55.57 | 1.22 | 0.25 |
| other goal, smaller steps | 10000 | -58.05 | 1.24 | 0.25 |

## What it makes

<sub>**kind** python</sub>

```python
# @name What it makes
def draw_digits(game, count=10):
    """Fair draws, not picked: made digits over the nearest one that it learned from."""
    plt.style.use("strata")
    fig, axes = plt.subplots(4, count, figsize=(count, 4.4))
    made = digit_games[game][0]
    last = made[DIGITS.rounds][:count]
    rows = {f"after {rounds:,} rounds": some[:count] for rounds, some in list(made.items())[:2]}
    rows |= {
        "at the end": last,
        "nearest it learned": learned[np.asarray(nearest(last, learned)[1])],
    }
    for line, (name, some) in zip(axes, rows.items(), strict=True):
        for ax, one in zip(line, some, strict=True):
            ax.imshow(one.reshape(28, 28), cmap="gray_r")
            ax.set_axis_off()
        line[0].set_title(name, loc="left", fontsize=9)
    fig.tight_layout()
    return fig


draw_digits("long game")
```

![cell output](results/2.png)

### Does it know them by heart?

The paper shows the nearest real digit next to some made ones. Here the distance to the nearest is
counted, for made digits and for new real ones. If the maker copied, its digits would be closer.

## How far is the nearest digit it learned from?

<sub>**kind** python</sub>

```python
# @name How far is the nearest digit it learned from?
makes = [list(digit_games[game][0].values())[-1][:2000] for game in STARTED]
near_new = np.asarray(nearest(new_pictures[:2000], learned)[0])
near_made = [np.asarray(nearest(some, learned)[0]) for some in makes]
heart = pd.DataFrame(
    [{"pictures": "new real digits", "distance to the nearest": np.median(near_new)}]
    + [
        {"pictures": f"made, {game}", "distance to the nearest": np.median(near)}
        for game, near in zip(STARTED, near_made, strict=True)
    ]
)
heart["times that of new ones"] = heart["distance to the nearest"] / np.median(near_new)
heart["closer than 1 in 100 new ones, %"] = [
    100 * (near < np.quantile(near_new, 0.01)).mean() for near in (near_new, *near_made)
]
heart.round(2)
```

**Output**

| pictures | distance to the nearest | times that of new ones | closer than 1 in 100 new ones, % |
| --- | --- | --- | --- |
| new real digits | 4.46 | 1 | 1 |
| made, long game | 4.86 | 1.09 | 0.1 |
| made, second start | 9.21 | 2.06 | 0 |
| made, third start | 5.08 | 1.14 | 0 |

### Does it make all ten?

*(Not in the paper.)* A maker can fool the judge with ones alone. A sorter that knows the ten digits
says what is made. That makers leave things out is known from later work, such as [Metz and
others](https://arxiv.org/abs/1611.02163), 2017.

## Which digits does it make?

<sub>**kind** python</sub>

```python
# @name Which digits does it make?
@jax.jit
def teach_sorter(x, y, key):
    """An ordinary network that tells the ten digits apart."""

    def wrong(net, x, y):
        said = jax.nn.log_softmax(through(net, x))
        return -said[jnp.arange(len(y)), y].mean()

    def step(state, key):
        some = jax.random.randint(key, (100,), 0, len(x))
        return adam(state, jax.grad(wrong)(state[0], x[some], y[some]), 0.001), None

    begin, learn = jax.random.split(key)
    keys = jax.random.split(learn, 6000)
    return jax.lax.scan(step, ready(small_layers(begin, (784, 256, 10))), keys)[0][0]


sorter = teach_sorter(jnp.array(learned), jnp.array(kinds[:50000]), jax.random.key(0))


def sorted_as(some):
    return np.asarray(through(sorter, some).argmax(axis=1))


def shares(some):
    """How many of every hundred are each of the ten digits."""
    return 100 * np.bincount(sorted_as(some), minlength=10) / len(some)


print(f"The sorter tells {100 * (sorted_as(new_pictures) == new_kinds).mean():.1f}% of new ones.")
which = pd.DataFrame(
    {"real": shares(new_pictures)}
    | {game: shares(list(digit_games[game][0].values())[-1]) for game in STARTED}
)
which.rename_axis("digit").reset_index().round(1)
```

**Output**

| digit | real | long game | second start | third start |
| --- | --- | --- | --- | --- |
| 0 | 9.9 | 11.7 | 0 | 8.5 |
| 1 | 11.4 | 16.4 | 0 | 25.4 |
| 2 | 10.4 | 6.6 | 0 | 7.2 |
| 3 | 10.2 | 8.4 | 0 | 7.7 |
| 4 | 9.9 | 10.9 | 100 | 8.5 |
| 5 | 8.8 | 5.8 | 0 | 5.6 |
| 6 | 9.6 | 9.4 | 0 | 8.5 |
| 7 | 10 | 9.8 | 0 | 14.6 |
| 8 | 9.6 | 9.1 | 0 | 6.7 |
| 9 | 10.2 | 11.8 | 0 | 7.4 |

```text title="stdout"
The sorter tells 98.0% of new ones.
```

### When the judge stands still

The paper warns that the maker must not learn too much while the judge does not, or it will put
many noises into one picture. It calls this "the Helvetica scenario". Here the maker takes 20 steps
for each one of the judge's. That gives the judge few steps in all, so games that simply stop after
as many steps of the judge stand beside it.

## When the judge stands still

<sub>**kind** python</sub>

```python
# @name When the judge stands still
# @timeout 7200
def variety(some):
    """How many kinds of digit there are, counted by how even they are: 10 when all are equally
    many. And how far apart two pictures are, on average, beside two real ones."""
    share = shares(some) / 100
    even = np.exp(-(share * np.log(np.clip(share, 1e-12, 1))).sum())

    def between(x):
        return np.sqrt(((x[:1000] - x[1000:2000]) ** 2).sum(axis=1)).mean()

    return {
        "kinds of digit": even,
        "apart, beside real ones": between(some) / between(new_pictures),
    }


# As many steps for the maker as in the short games, and one for the judge in every twenty. Beside
# it, games that stop after as few steps of the judge, with one of the maker's for each.
BRIEF = SHORT._replace(rounds=SHORT.rounds // 20)
STILL = SHORT._replace(maker_turns=20, rounds=SHORT.rounds // 20)
varieties = pd.DataFrame(
    [
        {"judge learns": how, "start": seed + 1} | variety(some)
        for how, games in (
            ("as often as the maker", [digit_games[game][0][SHORT.rounds] for game in STARTED]),
            (
                "as often, but stops early",
                [play_digits(BRIEF, seed)[0][BRIEF.rounds] for seed in range(3)],
            ),
            ("once in 20 steps", [play_digits(STILL, seed)[0][STILL.rounds] for seed in range(3)]),
        )
        for seed, some in enumerate(games)
    ]
)
varieties.round(2)
```

**Output**

| judge learns | start | kinds of digit | apart, beside real ones |
| --- | --- | --- | --- |
| as often as the maker | 1 | 9.1 | 1 |
| as often as the maker | 2 | 1 | 0.02 |
| as often as the maker | 3 | 8.84 | 0.98 |
| as often, but stops early | 1 | 1.1 | 0.07 |
| as often, but stops early | 2 | 1 | 0.05 |
| as often, but stops early | 3 | 1.16 | 0.05 |
| once in 20 steps | 1 | 1 | 0.03 |
| once in 20 steps | 2 | 1 | 0.04 |
| once in 20 steps | 3 | 1 | 0.03 |

### Is the score any good?

*(Not in the paper, which has its own doubts about it.)* [Theis, van den Oord and
Bethge](https://arxiv.org/abs/1511.01844) showed in 2016 that a list of averages of real digits can
score higher than real digits do. The same is tried here.

## What else scores well?

<sub>**kind** python</sub>

```python
# @name What else scores well?
from scipy.cluster.vq import kmeans2

centers = kmeans2(learned, 1000, iter=20, minit="points", rng=np.random.default_rng(0))[0]
rng = np.random.default_rng(1)
others = {
    "made digits, long game": digit_games["long game"][0][DIGITS.rounds],
    "real digits": learned[rng.permutation(len(learned))[:10000]],
    "1,000 averages of real digits": centers.astype(np.float32),
}
fooled = pd.DataFrame([{"scored": name} | window_score(some) for name, some in others.items()])
fooled.round(2)
```

**Output**

| scored | score | give or take | width |
| --- | --- | --- | --- |
| made digits, long game | 163.6 | 1.72 | 0.2 |
| real digits | 246.4 | 1.91 | 0.18 |
| 1,000 averages of real digits | 283.6 | 1.66 | 0.18 |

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


def between(values, digits=0):
    return f"{min(values):.{digits}f} to {max(values):.{digits}f}"


score = scores.set_index(["game", "rounds"])["score"]
best = score["long game", DIGITS.rounds]
short = [score[game, SHORT.rounds] for game in STARTED]
other = [score[game, SHORT.rounds] for game in digit_games if game not in STARTED]
broken = int(np.isnan(other).sum())
times = early[GOALS[0]] / early[GOALS[1]]
far = fits[["times as far as real, 1,000 points", "with 5,000"]]
near = (far <= 2).sum()
says = fits[["says of real", "says of made"]].to_numpy()
off = fits["off one half by"]
fresh = fits["a fresh judge is right on, %"]
second = nearness[nearness["rounds"] > POINTS.rounds / 2]["correlation"]
known = heart["times that of new ones"][1:]
usual, brief, stuck = (
    rows.set_index("start") for _, rows in varieties.groupby("judge learns", sort=False)
)
STILL_MARKS = ("kinds of digit", "apart, beside real ones")
claims = pd.DataFrame(
    [
        (
            "Two networks against each other find where the data come from",
            "at most twice as far as real points are from real ones in "
            f"{near.iloc[0]} of {len(far)} games with 1,000 points and {near.iloc[1]} with 5,000",
            word((far <= 2).groupby(fits["points"]).sum().ge(4).to_numpy().ravel()),
        ),
        (
            "In the end the judge cannot tell real from made, and says one half",
            f"it says {between(says.ravel(), 2)} on average, off one half by {between(off, 2)}, "
            f"and a fresh one is right on {between(fresh, 0)}%",
            word(
                [((says >= 0.45) & (says <= 0.55)).all(), (off <= 0.05).all(), (fresh <= 55).all()]
            ),
        ),
        (
            "On the way the judge stays near the best there is",
            f"correlation {between(second, 2)} in the second half",
            word([(second > 0.9).all()]),
        ),
        (
            "Raising log D gives much stronger slopes early than lowering log(1 - D)",
            f"{between(times, 1)} times as strong in the first 1,000 rounds; score "
            f"{between(short)}, against {np.nanmax(other):.0f} at best, and {broken} of "
            f"{len(other)} fell apart",
            word([(times >= 10).all(), min(short) > np.nanmax(other)]),
        ),
        (
            "Its digits score as well as the best before it",
            f"{best:.0f}, against 225 in the paper and 214 before it",
            word([best >= 215]),
        ),
        (
            "It has not learned the digits by heart",
            f"made digits are {between(known, 2)} times as far from the nearest as new ones are",
            word(known >= 0.9),
        ),
        (
            "A maker that learns while the judge stands still makes the same thing again and again",
            f"kinds of digit: {between(stuck[STILL_MARKS[0]], 1)}, against "
            f"{between(usual[STILL_MARKS[0]], 1)}, and {between(brief[STILL_MARKS[0]], 1)} when "
            "that stops early",
            word(
                stuck[what].max() < fair[what].min()
                for what in STILL_MARKS
                for fair in (usual, brief)
            ),
        ),
        ("It makes faces and small photos too", "", "not tested"),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
```

**Output**

| the paper says | here | verdict |
| --- | --- | --- |
| Two networks against each other find where the data come from | at most twice as far as real points are from real ones in 10 of 10 games with 1,000 points and 4 with 5,000 | in part |
| In the end the judge cannot tell real from made, and says one half | it says 0.50 to 0.51 on average, off one half by 0.01 to 0.02, and a fresh one is right on 50 to 58% | in part |
| On the way the judge stays near the best there is | correlation 0.33 to 0.48 in the second half | does not hold |
| Raising log D gives much stronger slopes early than lowering log(1 - D) | 6.9 to 7.3 times as strong in the first 1,000 rounds; score -510 to 86, against -58 at best, and 0 of 2 fell apart | does not hold |
| Its digits score as well as the best before it | 164, against 225 in the paper and 214 before it | does not hold |
| It has not learned the digits by heart | made digits are 1.09 to 2.06 times as far from the nearest as new ones are | holds |
| A maker that learns while the judge stands still makes the same thing again and again | kinds of digit: 1.0 to 1.0, against 1.0 to 9.1, and 1.0 to 1.2 when that stops early | in part |
| It makes faces and small photos too |  | not tested |

## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. Three marks became
stricter after it: the first test must also pass with 5,000 points, the judge's answers must be
within 0.05 of one half on average, and not only their average, and a judge that stands still must
also do worse than a short game.
What differs from the paper, and what was settled later:

- **The settings for digits** are the ones the authors published with their code: the same layers,
  first weights, steps and numbers left out. How long the authors
  played is not in the code or the paper.
- **The games were played three times.** The first had two settings wrong: how fast the steps gain
  speed, and the judge's slopes, which were twice as large. No game with the usual goal fell apart,
  and the long one scored 158. In the second the settings were right, but the maker moved after the
  judge, as the paper writes it, and the long game fell apart. Now both move at once, as in the
  authors' code. In both earlier runs raising log D gave slopes 13 to 16 times as strong.
- **A longer game** of 120,000 rounds, from the same start, was played outside the notebook. It
  scored 166 after 48,000 rounds, 181 after 96,000 and 187 at the end.
- **How often a game falls apart** was tried outside the notebook, for 5,000 rounds: one of six
  starts when both move at once, one of three when they take turns.
- **The points on a line and in a plane** are not in the paper, which only draws its idea. They have
  small networks that learn with Adam, which came after the paper.
- **How many points** the first test compares was left open in the list. Each number is the average
  of 20 draws.
- **The other goal** gets two sizes of steps, since with the authors' own it can fly apart.
- **Faces** are not public, and for small photos the paper gives no number.

A cell that says *not tested* is one that this notebook cannot answer.

## The main claims, tested

<sub>**kind** python</sub>

```python
# @name The main claims, tested
NOTHING = ("", "not tested")
WHERE = (
    "abstract; section 3; figure 1",
    "abstract; section 4.1",
    "sections 3 and 4; figure 1",
    "section 3",
    "section 5; table 1",
    "section 5; figure 2",
    "section 6",
    "section 5; table 1; figure 2",
)
real_score, average_score = (fooled["score"][n] for n in (1, 2))
least = which.drop(columns="real").min()
BEYOND = {
    0: (
        f"all ten digits: the rarest is {between(least, 1)}% of what is made",
        word([(least >= 5).all()]),
    ),
    4: (
        f"is the score a fair one: real digits get {real_score:.0f}, averages of them "
        f"{average_score:.0f}, made ones {best:.0f}",
        word([real_score > best, real_score > average_score]),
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
| Two networks against each other find where the data come from | abstract; section 3; figure 1 | at most twice as far as real points are from real ones in 10 of 10 games with 1,000 points and 4 with 5,000 | in part | all ten digits: the rarest is 0.0 to 5.8% of what is made | does not hold |
| In the end the judge cannot tell real from made, and says one half | abstract; section 4.1 | it says 0.50 to 0.51 on average, off one half by 0.01 to 0.02, and a fresh one is right on 50 to 58% | in part |  | not tested |
| On the way the judge stays near the best there is | sections 3 and 4; figure 1 | correlation 0.33 to 0.48 in the second half | does not hold |  | not tested |
| Raising log D gives much stronger slopes early than lowering log(1 - D) | section 3 | 6.9 to 7.3 times as strong in the first 1,000 rounds; score -510 to 86, against -58 at best, and 0 of 2 fell apart | does not hold |  | not tested |
| Its digits score as well as the best before it | section 5; table 1 | 164, against 225 in the paper and 214 before it | does not hold | is the score a fair one: real digits get 246, averages of them 284, made ones 164 | in part |
| It has not learned the digits by heart | section 5; figure 2 | made digits are 1.09 to 2.06 times as far from the nearest as new ones are | holds |  | not tested |
| A maker that learns while the judge stands still makes the same thing again and again | section 6 | kinds of digit: 1.0 to 1.0, against 1.0 to 9.1, and 1.0 to 1.2 when that stops early | in part |  | not tested |
| It makes faces and small photos too | section 5; table 1; figure 2 |  | not tested |  | not tested |

## Use it

- **Your own points.** Write a function that draws some, add it to `SHAPES`, and see how far the
  made ones are from the real ones.
- **Your own pictures.** `play` takes rows of numbers between 0 and 1. `beginners` starts both
  players the way the authors did, with the maker's first pictures as gray as the real ones.
- **Do not trust the score alone.** Look at the pictures, count what kinds there are, and score a
  list of averages too.
- **Cite the paper** for the idea: Goodfellow, Pouget-Abadie, Mirza, Xu, Warde-Farley, Ozair,
  Courville and Bengio, *Generative Adversarial Nets*, NeurIPS 2014. Cite this notebook for the
  check. The settings are the [authors' own](https://github.com/goodfeli/adversarial).

*Data: [MNIST](https://ossci-datasets.s3.amazonaws.com/mnist/) of LeCun, Cortes and Burges.*
