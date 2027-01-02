# Fourier Features, rebuilt

*Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains* (Tancik,
Srinivasan, Mildenhall, Fridovich-Keil, Raghavan, Singhal, Ramamoorthi, Barron and Ng, NeurIPS 2020,
[arXiv:2006.10739](https://arxiv.org/abs/2006.10739)).

Ask a small network "what color is the picture at this place?" and it learns a blur. The paper's fix
is one line: do not hand it the place, hand it the sine and cosine of many waves across the place.
The trick is the one behind the "neural radiance fields" that turn photos into scenes.

Here the paper's curves, pictures and head scans are learned again, and then the same waves are
tried without a network, and the pictures without waves or network.

## Networks that take places, or waves of places

<sub>**kind** python</sub>

```python
# @name Networks that take places, or waves of places
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

# Each network has 4 layers and is asked for a value at a place. Before it sees the place, the place
# may be turned into waves: the sine and cosine of 2 pi b times it, for a list of frequencies b,
# each with its own weight. Without waves it sees the place itself.


def waves(places, weights, frequencies):
    """Places as waves. Each row of `frequencies` is a direction and a speed."""
    turned = 2 * jnp.pi * places @ frequencies.T
    return jnp.concatenate([weights * jnp.sin(turned), weights * jnp.cos(turned)], 1)


def start(key, sizes, spread):
    """Weights drawn as bell curves of the given spread for a layer's inputs and outputs, and no
    shifts."""
    layers = []
    for ins, outs in zip(sizes[:-1], sizes[1:]):
        key, here = jax.random.split(key)
        layers.append((spread(ins, outs) * jax.random.normal(here, (ins, outs)), jnp.zeros(outs)))
    return layers


def by_inputs(ins, outs):
    return ins**-0.5


def by_both(ins, outs):
    return (2 / (ins + outs)) ** 0.5


def answer(layers, seen):
    """What the network says for what it sees: bent at 0 after each layer but the last."""
    for w, b in layers[:-1]:
        seen = jax.nn.relu(seen @ w + b)
    w, b = layers[-1]
    return seen @ w + b


@partial(jax.jit, static_argnums=(0, 4, 5))
def learn(loss, layers, told, size, rounds, at_once=None):
    """`rounds` steps of Adam, each on all there is to learn from, or on `at_once` of it drawn by
    chance."""

    def step(held, turn):
        layers, first, second = held
        now = told
        if at_once:
            key = jax.random.fold_in(jax.random.key(0), turn)
            some = jax.random.randint(key, (at_once,), 0, len(told[0]))
            now = jax.tree.map(lambda t: t[some], told)
        slopes = jax.grad(loss)(layers, now)
        first = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, first, slopes)
        second = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g * g, second, slopes)
        fast, slow = 1 - 0.9**turn, 1 - 0.999**turn
        layers = jax.tree.map(
            lambda w, m, v: w - size * (m / fast) / (jnp.sqrt(v / slow) + 1e-8),
            layers,
            first,
            second,
        )
        return (layers, first, second), None

    none = jax.tree.map(jnp.zeros_like, layers)
    return jax.lax.scan(step, (layers, none, none), jnp.arange(1, rounds + 1))[0][0]
```

## A curve, and the theory

The paper explains the trick by a theory of very wide networks: each pattern in the error fades at a
pace of its own, which can be worked out before the network learns anything. For a plain network
the fast patterns have a pace near zero. Waves change the paces.

Each wave has a weight. If all weigh the same, the fast ones are learned as soon as the slow ones.
If only the slowest is there, the network is nearly a plain one.

## Learn a few points of a curve, and work out what wide networks would do

<sub>**kind** python</sub>

```python
# @name Learn a few points of a curve, and work out what wide networks would do
# @timeout 7200
# Each curve is a sum of waves of random heights, with less of the faster ones, as in the authors'
# notebook. A network is shown 32 points of it and asked for the 224 between them. It learns by
# plain steps, all 32 points at once. The authors take 50,000 steps of 0.00001; with steps so small
# only the two multiplied matter, so this takes 5,000 of 0.0001.
import jax
import numpy as np
import pandas as pd

KNOWN, TIMES = 32, 8
WIDE, STEP, STEPS = 1024, 1e-4, 5000
LOOKS = 51  # times at which the errors are noted, from the start to the end
FADING = {"all waves alike": 0.0, "less of the faster ones": 1.0, "only the slowest": np.inf}


def curve_of(key, points, fading, kept):
    """`points` values of a random curve, its waves weighted by 1 / (number of turns) ^ fading.
    Of the list of frequencies, those from number `kept` on are left out."""
    order = np.minimum(np.arange(points), points - np.arange(points)) + 1.0
    weights = np.where(np.arange(points) < kept, order**-fading, 0)
    parts = np.asarray(jax.random.normal(key, (points, 2)))
    return np.real(np.fft.ifft((parts[:, 0] + 1j * parts[:, 1]) * weights))


def kernel_of(ours, theirs, width, layers=4):
    """How much a step on one place moves the answer at another, for a network so wide that its
    weights hardly move: the neural tangent kernel, for weights drawn by `by_inputs`."""
    count = ours.shape[1]
    alike, moved = ours @ theirs.T / count, ours @ theirs.T + 1
    one, other = (ours**2).sum(1) / count, (theirs**2).sum(1) / count
    for _ in range(layers - 1):
        sizes = np.sqrt(np.outer(one, other)) + 1e-12
        angle = np.arccos(np.clip(alike / sizes, -1, 1))
        both_on = (np.pi - angle) / (2 * np.pi)
        alike = sizes * (np.sin(angle) + (np.pi - angle) * np.cos(angle)) / (2 * np.pi)
        moved = moved * both_on + width * alike + 1
        one, other = one / 2, other / 2
    return moved


def half_squares(layers, seen, told):
    return ((answer(layers, seen)[:, 0] - told) ** 2).sum() / 2


@jax.jit
def followed(layers, seen, told, everywhere):
    """The network's answers everywhere at each of the `LOOKS`."""

    def step(layers, _):
        slopes = jax.grad(half_squares)(layers, seen, told)
        return jax.tree.map(lambda w, g: w - STEP * g, layers, slopes), None

    def stretch(layers, _):
        said = answer(layers, everywhere)[:, 0]
        return jax.lax.scan(step, layers, length=STEPS // (LOOKS - 1))[0], said

    return jax.lax.scan(stretch, layers, length=LOOKS)[1]


def foretold(first, seen, told, everywhere):
    """The same answers by the kernel: each pattern in the error fades at its own pace, from the
    answers the network starts with."""
    within, across = kernel_of(seen, seen, WIDE), kernel_of(everywhere, seen, WIDE)
    paces, patterns = np.linalg.eigh(within)
    error = patterns.T @ (told - first[::TIMES])
    out = []
    for done in np.linspace(0, STEP * STEPS, LOOKS):
        out.append(first + across @ (patterns @ (-np.expm1(-paces * done) / paces * error)))
    return np.array(out)


places = np.arange(KNOWN * TIMES)[:, None] / (KNOWN * TIMES)
turns = np.arange(1, KNOWN // 2 + 1)
between = np.arange(KNOWN * TIMES) % TIMES != 0
rows, learned_curves = [], {}
for number in range(4):
    key = jax.random.key(number)
    curve = curve_of(key, KNOWN * TIMES, 1.0, KNOWN * TIMES // 4)
    curve = (curve - curve.min()) / np.ptp(curve) - 0.5
    for name, fading in {**FADING, "no waves": None}.items():
        if fading is None:
            everywhere = places - 0.5
        else:
            weights = turns**-fading
            weights = weights / np.sqrt((weights**2).sum())
            everywhere = np.asarray(waves(places, weights, turns[:, None].astype(np.float32)))
        layers = start(
            jax.random.key(100 + number), (everywhere.shape[1], WIDE, WIDE, WIDE, 1), by_inputs
        )
        seen = np.asarray(everywhere[::TIMES], np.float32)
        said = np.asarray(
            followed(layers, seen, curve[::TIMES].astype(np.float32), everywhere.astype(np.float32))
        ).astype(float)
        theory = foretold(said[0], everywhere[::TIMES].astype(float), curve[::TIMES], everywhere)
        off, off_theory = ((said - curve) ** 2), ((theory - curve) ** 2)
        fast = np.abs(np.fft.rfft(said[-1, ::TIMES] - curve[::TIMES]))[11:]
        rows.append(
            {
                "the network sees": name,
                "curve": number,
                "error on the points shown": off[-1, ::TIMES].mean(),
                "foretold": off_theory[-1, ::TIMES].mean(),
                "error between them": off[-1, between].mean(),
                "foretold between": off_theory[-1, between].mean(),
                "left of the fastest third": (fast**2).mean(),
            }
        )
        learned_curves[name, number] = {
            "curve": curve,
            "said": said[-1],
            "shown": off[:, ::TIMES].mean(1),
            "shown, foretold": off_theory[:, ::TIMES].mean(1),
        }
curve_runs = pd.DataFrame(rows)
curve_runs.groupby("the network sees", sort=False).mean().drop(columns="curve")
```

**Output**

| the network sees | error on the points shown | foretold | error between them | foretold between | left of the fastest third |
| --- | --- | --- | --- | --- | --- |
| all waves alike | 8.68e-06 | 1.054e-05 | 0.01115 | 0.01172 | 0.0001876 |
| less of the faster ones | 0.0007733 | 0.0004898 | 0.008141 | 0.008154 | 0.05048 |
| only the slowest | 0.008374 | 0.004894 | 0.01276 | 0.01068 | 0.2429 |
| no waves | 0.02922 | 0.02995 | 0.03324 | 0.03401 | 0.3052 |

## Too little, too much, and about right

<sub>**kind** python</sub>

```python
# @name Too little, too much, and about right
import matplotlib.pyplot as plt

CURVE_COLORS = dict(zip([*FADING, "no waves"], ("#c2410c", "#0f766e", "#6d28d9", "#57534e")))


def draw_curves():
    plt.style.use("strata")
    fig, axes = plt.subplots(2, 4, figsize=(14, 6), layout="constrained")
    times = np.linspace(0, STEPS, LOOKS)
    for top, bottom, name in zip(*axes, CURVE_COLORS, strict=True):
        run = learned_curves[name, 0]
        top.plot(places[:, 0], run["curve"], color="0.7", lw=3, label="the curve")
        top.plot(places[:, 0], run["said"], color=CURVE_COLORS[name], lw=1.2, label="the network")
        top.plot(places[::TIMES, 0], run["curve"][::TIMES], "k.", ms=5, label="points shown")
        top.set(title=name, xticks=[], ylim=(-0.75, 0.75))
        for number in range(4):
            run = learned_curves[name, number]
            bottom.semilogy(
                times,
                run["shown"],
                color=CURVE_COLORS[name],
                lw=1,
                label="seen" if not number else None,
            )
            bottom.semilogy(
                times, run["shown, foretold"], "k--", lw=1, label="foretold" if not number else None
            )
        bottom.set(xlabel="steps", ylim=(1e-7, 1))
    axes[0, 0].legend(fontsize=8)
    axes[1, 0].set_ylabel("error on the points shown")
    axes[1, 3].legend()
    return fig


draw_curves()
```

![cell output](results/1.png)

## How to draw the waves

In two dimensions or more nobody can use all the waves, so the paper draws a few by chance. It says
that only how widely they spread matters, and not the shape they are drawn from.

## Sixteen waves, drawn in four ways

<sub>**kind** python</sub>

```python
# @name Sixteen waves, drawn in four ways
# @timeout 7200
# Now 1,024 points of a curve are shown and the 1,024 between them asked for, as in the authors'
# notebook: 16 frequencies drawn by chance, or all 1 to 512 of them at once.
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

SHOWN, DRAWN = 1024, 16
SCALES = 2.0 ** np.linspace(-4, 2.75, 7)
# The factor is what the authors multiply the scale by, so that the four are about as wide.
SHAPES = {
    "bell": lambda key, scale: 32 * scale * jax.random.normal(key, (DRAWN,)),
    "even": lambda key, scale: 64 * scale * jax.random.uniform(key, (DRAWN,)),
    "even in the logs": lambda key, scale: (80 * scale) ** jax.random.uniform(key, (DRAWN,)),
    "two-sided": lambda key, scale: 20 * scale * jax.random.laplace(key, (DRAWN,)),
}
KINDS = {
    0.5: 0.4,
    1.0: 0.75,
    1.5: 1.5,
}  # kinds of curve, and the authors' best fading for all waves
CURVES = 2


def half_squares_of(layers, told):
    seen, told = told
    return ((answer(layers, seen)[:, 0] - told) ** 2).sum() / 2


def tried(key, curve, weights, frequencies):
    """Errors on the points shown and between them after 1,000 steps of Adam."""
    places = jnp.arange(2 * SHOWN)[:, None] / (2 * SHOWN)
    weights = weights / jnp.sqrt((weights**2).sum())
    seen = waves(places, weights, frequencies[:, None])
    layers = start(key, (seen.shape[1], 256, 256, 256, 1), by_inputs)
    layers = learn(half_squares_of, layers, (seen[::2], curve[::2]), 2e-3, 1000)
    off = (answer(layers, seen)[:, 0] - curve) ** 2
    return float(off[::2].mean()), float(off[1::2].mean())


rows = []
for kind, fading in KINDS.items():
    curves = [curve_of(jax.random.key(50 + n), 2 * SHOWN, kind, 2 * SHOWN) for n in range(CURVES)]
    lowest = min(curve.min() for curve in curves)
    width = max(curve.max() for curve in curves) - lowest
    for number, curve in enumerate(curves):
        curve = jnp.float32((curve - lowest) / width - 0.5)
        turns = jnp.arange(1.0, SHOWN // 2 + 1)
        shown, between = tried(jax.random.key(number), curve, turns**-fading, turns)
        rows.append((kind, number, "all of them", np.nan, np.nan, shown, between))
        for shape, draw in SHAPES.items():
            for n, scale in enumerate(SCALES):
                key, other = jax.random.split(jax.random.key(1000 * number + n))
                drawn = draw(key, scale)
                shown, between = tried(other, curve, jnp.ones(DRAWN), drawn)
                spread = float(jnp.sqrt((drawn**2).mean()))
                rows.append((kind, number, shape, scale, spread, shown, between))
spread_runs = pd.DataFrame(
    rows,
    columns=["kind", "curve", "drawn", "scale", "spread", "error on the points shown", "error"],
)
spread_runs.groupby(["kind", "drawn", "scale"], sort=False, dropna=False)["error"].mean().unstack(
    "drawn"
)
```

**Output**

| kind | scale | all of them | bell | even | even in the logs | two-sided |
| --- | --- | --- | --- | --- | --- | --- |
| 0.5 |  | 0.008128 |  |  |  |  |
| 0.5 | 0.0625 |  | 0.009307 | 0.00913 | 0.008803 | 0.009458 |
| 0.5 | 0.1363 |  | 0.007735 | 0.007889 | 0.007767 | 0.007959 |
| 0.5 | 0.2973 |  | 0.007266 | 0.007405 | 0.00746 | 0.007797 |
| 0.5 | 0.6484 |  | 0.007451 | 0.007476 | 0.007485 | 0.007782 |
| 0.5 | 1.414 |  | 0.00764 | 0.007611 | 0.007506 | 0.007446 |
| 0.5 | 3.084 |  | 0.007883 | 0.007806 | 0.007797 | 0.007825 |
| 0.5 | 6.727 |  | 0.009059 | 0.01471 | 0.008123 | 0.007803 |
| 1 |  | 0.0002016 |  |  |  |  |
| 1 | 0.0625 |  | 0.0007318 | 0.0007538 | 0.0005848 | 0.0008166 |
| 1 | 0.1363 |  | 0.0003542 | 0.0003112 | 0.0003605 | 0.0004926 |
| 1 | 0.2973 |  | 0.000247 | 0.0002338 | 0.0002768 | 0.0003134 |
| 1 | 0.6484 |  | 0.0002013 | 0.0001685 | 0.0001961 | 0.0002039 |
| 1 | 1.414 |  | 0.0001718 | 0.0001814 | 0.000173 | 0.0001702 |
| 1 | 3.084 |  | 0.0003126 | 0.0003618 | 0.0002017 | 0.0002391 |
| 1 | 6.727 |  | 0.003152 | 0.01175 | 0.0004595 | 0.0007503 |
| 1.5 |  | 1.429e-06 |  |  |  |  |
| 1.5 | 0.0625 |  | 3.876e-05 | 2.562e-05 | 2.107e-05 | 4.711e-05 |
| 1.5 | 0.1363 |  | 8.285e-06 | 7.39e-06 | 8.525e-06 | 1.084e-05 |
| 1.5 | 0.2973 |  | 3.298e-06 | 2.35e-06 | 3.498e-06 | 4.667e-06 |

*…showing 20 of 24 rows*

## It is the spread that counts

<sub>**kind** python</sub>

```python
# @name It is the spread that counts

SHAPE_COLORS = dict(zip(SHAPES, ("#0f766e", "#c2410c", "#6d28d9", "#a16207")))


def draw_spreads():
    plt.style.use("strata")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for axis, kind in zip(axes, KINDS, strict=True):
        runs = spread_runs[spread_runs["kind"] == kind]
        for shape, color in SHAPE_COLORS.items():
            some = runs[runs["drawn"] == shape]
            axis.loglog(some["spread"], some["error"], "o", ms=5, color=color, label=shape)
        axis.axhline(
            runs[runs["drawn"] == "all of them"]["error"].mean(),
            color="0.5",
            ls="--",
            label="all 512",
        )
        axis.set(title=f"waves fading as 1 / turns^{kind}", xlabel="spread of the 16 waves drawn")
    axes[0].set_ylabel("error between the points shown")
    axes[0].legend(fontsize=8)
    return fig


draw_spreads()
```

![cell output](results/2.png)

## Pictures

Now the network is told the colors at a quarter of a picture's points and has to say what lies
between them. It sees each place in one of four ways:

- **the place itself**, two numbers;
- **one wave a side**, four numbers;
- **waves along the sides**, each about twice as fast as some before it: what is called "positional
  encoding";
- **bell-shaped waves**, in directions and at speeds drawn from a bell curve.

A network has 4 layers of 256, and a picture 512 points a side, as in the paper.

## Photos, and pictures of text

<sub>**kind** python</sub>

```python
# @name Photos, and pictures of text
# @fetch photos_file https://huggingface.co/datasets/danjacobellis/kodak/resolve/8ad2123f7cc141390636df3632dda7c77a7914b1/data/validation-00000-of-00001.parquet
# The Kodak set: 24 photos often used to compare ways of storing pictures, here the middle 512 by
# 512 points of each. The authors take the same from another set of photos. Their pictures of text
# are not published; these are drawn from their description: words of letters by chance, in sizes
# and colors by chance, on white.
import io

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

SIDE = 512
LETTERS = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")


def photo_of(stored):
    photo = Image.open(io.BytesIO(stored)).convert("RGB")
    left, upper = (photo.width - SIDE) // 2, (photo.height - SIDE) // 2
    return np.asarray(photo.crop((left, upper, left + SIDE, upper + SIDE)), np.float32) / 255


def text_of(seed):
    rng = np.random.default_rng(seed)
    page = Image.new("RGB", (SIDE, SIDE), "white")
    pen = ImageDraw.Draw(page)
    for _ in range(12):
        word = "".join(rng.choice(LETTERS, rng.integers(3, 9)))
        size, color = int(rng.integers(40, 140)), tuple(int(c) for c in rng.integers(0, 256, 3))
        where = tuple(int(c) for c in rng.integers(-60, 460, 2))
        pen.text(where, word, fill=color, font=ImageFont.load_default(size))
    return np.asarray(page, np.float32) / 255


stored_photos = pq.read_table(photos_file)["image"].to_pylist()
all_pictures = {
    "photos": np.stack([photo_of(stored["bytes"]) for stored in stored_photos]),
    "text": np.stack([text_of(seed) for seed in range(24)]),
}
{name: pictures.shape for name, pictures in all_pictures.items()}
```

```text title="Output (pickled; its preview)"
{'photos': (24, 512, 512, 3), 'text': (24, 512, 512, 3)}
```

## Learn a quarter of each picture's points, and guess the rest

<sub>**kind** python</sub>

```python
# @name Learn a quarter of each picture's points, and guess the rest
# @timeout 7200
# Every other point of every other row is shown; the points half-way between those, on the
# diagonal, are asked for. Scored as the paper does: 10 times the log of 1 over the mean squared
# error, so 10 more is an error ten times smaller.
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

ROUNDS, AT_ONCE, WAVES = 2000, 1024, 256
TO_CHOOSE, TO_SCORE = range(2), range(2, 8)  # pictures to choose the spread by, and to score
SPREADS = {"bell-shaped waves": (5, 10, 14, 20), "waves along the sides": (4, 5, 6, 7)}
# What is tried for each way: pairs of a spread and a size of step. The authors take steps of 0.001
# with many waves.
PLAIN = [(0, pace) for pace in (1e-3, 3e-3, 1e-2)]
SETTINGS = {
    "the place itself": PLAIN,
    "one wave a side": PLAIN,
    **{how: [(spread, 1e-3) for spread in spreads] for how, spreads in SPREADS.items()},
}


def seen_as(how, spread, places):
    """What the network is given for the places of a picture, each between 0 and 1."""
    if how == "the place itself":
        return places
    if how == "one wave a side":
        return waves(places, 1.0, jnp.eye(2))
    if how == "waves along the sides":
        speeds = 2.0 ** (spread * jnp.arange(WAVES // 2) / (WAVES // 2))
        return waves(places, 1.0, jnp.concatenate([jnp.outer(speeds, d) for d in jnp.eye(2)]))
    return waves(places, 1.0, spread * jax.random.normal(jax.random.key(7), (WAVES, 2)))


def score_of(said, truth):
    return float(-10 * np.log10(((np.asarray(said) - np.asarray(truth)) ** 2).mean()))


def square_loss(layers, told):
    seen, colors = told
    return ((jax.nn.sigmoid(answer(layers, seen)) - colors) ** 2).mean() / 2


rows_down, across = np.meshgrid(np.arange(SIDE), np.arange(SIDE), indexing="ij")
grid = jnp.float32(np.stack([rows_down, across], 2) / SIDE)


def painted_by(how, spread, picture, pace, at_once=AT_ONCE):
    """The whole picture as the network gives it."""
    seen = seen_as(how, spread, grid.reshape(-1, 2)).reshape(SIDE, SIDE, -1)
    layers = start(jax.random.key(0), (seen.shape[2], 256, 256, 256, 3), by_both)
    shown = seen[::2, ::2].reshape(-1, seen.shape[2]), picture[::2, ::2].reshape(-1, 3)
    layers = learn(square_loss, layers, shown, pace, ROUNDS, at_once)
    said = [jax.nn.sigmoid(answer(layers, line)) for line in jnp.split(seen, 8)]
    return np.asarray(jnp.concatenate(said))
```

## Each way of giving the place, on photos and on text

<sub>**kind** python</sub>

```python
# @name Each way of giving the place, on photos and on text
# @timeout 10800
# The spread of the waves, or without many waves the size of the steps, is chosen on two pictures
# of each kind. What is chosen is scored on six others.
def scores(how, spread, pace, picture):
    said = painted_by(how, spread, picture, pace)
    return [score_of(said[n::2, n::2], picture[n::2, n::2]) for n in (0, 1)], said


rows, chosen_settings, paintings = [], {}, {}
for kind, pictures in all_pictures.items():
    for how, settings in SETTINGS.items():
        guesses = {
            one: np.mean([scores(how, *one, pictures[n])[0][1] for n in TO_CHOOSE])
            for one in settings
        }
        chosen = chosen_settings[kind, how] = max(guesses, key=guesses.get)
        for number in TO_SCORE:
            (shown, between), said = scores(how, *chosen, pictures[number])
            rows.append((kind, how, *chosen, number, shown, between))
            if number == TO_SCORE[0]:
                paintings[kind, how] = said
painted_runs = pd.DataFrame(
    rows,
    columns=[
        "pictures",
        "the network sees",
        "spread",
        "step size",
        "number",
        "points shown",
        "score",
    ],
)
painted_runs.groupby(["pictures", "the network sees"], sort=False)[
    ["spread", "step size", "points shown", "score"]
].mean()
```

**Output**

| pictures | the network sees | spread | step size | points shown | score |
| --- | --- | --- | --- | --- | --- |
| photos | the place itself | 0 | 0.01 | 20.14 | 19.81 |
| photos | one wave a side | 0 | 0.001 | 21.38 | 20.87 |
| photos | bell-shaped waves | 14 | 0.001 | 30.09 | 24.51 |
| photos | waves along the sides | 6 | 0.001 | 29.35 | 24.44 |
| text | the place itself | 0 | 0.001 | 14.24 | 14.23 |
| text | one wave a side | 0 | 0.003 | 16 | 15.91 |
| text | bell-shaped waves | 14 | 0.001 | 31.69 | 23.52 |
| text | waves along the sides | 6 | 0.001 | 30.46 | 22.95 |

## A scan

In a scanner nobody sees the points, only how much lies along each line through the head. The
network still paints the picture, and is corrected by the sums alone.

## A head seen through from 20 sides

<sub>**kind** python</sub>

```python
# @name A head seen through from 20 sides
# @timeout 7200
# The pictures are made-up heads of ellipses, the Shepp-Logan phantom with each ellipse moved and
# changed a little by chance. What is shown is only how much lies along each of 64 lines, from each
# of 20 sides. The network still says what is at each place; its picture is added up along the
# lines and compared. The picture is 64 points a side here, 512 in the paper.
HEAD_SIDE, SIDES, SCAN_ROUNDS = 64, 20, 1000
HEADS_TO_CHOOSE, HEADS_TO_SCORE = range(1), range(1, 5)
SCAN_SPREADS = {"bell-shaped waves": (2, 3, 4, 6), "waves along the sides": (2, 3, 4, 5)}
# How dark, half as wide, half as high, middle across, middle up, turned by (degrees): Shepp and
# Logan's ten, with Toft's darkness.
ELLIPSES = np.array(
    [
        (1.0, 0.69, 0.92, 0, 0, 0),
        (-0.8, 0.6624, 0.874, 0, -0.0184, 0),
        (-0.2, 0.11, 0.31, 0.22, 0, -18),
        (-0.2, 0.16, 0.41, -0.22, 0, 18),
        (0.1, 0.21, 0.25, 0, 0.35, 0),
        (0.1, 0.046, 0.046, 0, 0.1, 0),
        (0.1, 0.046, 0.046, 0, -0.1, 0),
        (0.1, 0.046, 0.023, -0.08, -0.605, 0),
        (0.1, 0.023, 0.023, 0, -0.606, 0),
        (0.1, 0.023, 0.046, 0.06, -0.605, 0),
    ]
)


def head_of(seed, fine=4):
    """A head, each point the mean of 16 places in it. The skull (the first two) moves as one."""
    rng = np.random.default_rng(seed)
    points = (np.arange(HEAD_SIDE * fine) + 0.5) / (HEAD_SIDE * fine) * 2 - 1
    across, up = np.meshgrid(points, -points)
    page = np.zeros_like(across)
    moves = rng.normal(0, 1, ELLIPSES.shape) * (0.02, 0.01, 0.01, 0.02, 0.02, 5)
    moves[:2] = moves[0] * (0, 1, 1, 1, 1, 1)
    for dark, wide, high, x, y, turned in ELLIPSES + moves:
        c, s = np.cos(np.radians(turned)), np.sin(np.radians(turned))
        one, other = (across - x) * c + (up - y) * s, (up - y) * c - (across - x) * s
        page += dark * ((one / wide) ** 2 + (other / high) ** 2 <= 1)
    return np.clip(page, 0, 1).reshape(HEAD_SIDE, fine, HEAD_SIDE, fine).mean((1, 3))


def lines_through():
    """For each side and line, how much of each point of the picture lies on it."""
    matrix = np.zeros((SIDES * HEAD_SIDE, HEAD_SIDE + 2, HEAD_SIDE + 2), np.float32)
    steps = np.arange(HEAD_SIDE) - (HEAD_SIDE - 1) / 2
    for side in range(SIDES):
        c, s = np.cos(np.pi * side / SIDES), np.sin(np.pi * side / SIDES)
        aside, along = np.meshgrid(steps, steps, indexing="ij")
        down = np.clip(aside * s + along * c + (HEAD_SIDE + 1) / 2, 0, HEAD_SIDE + 0.999)
        right = np.clip(aside * c - along * s + (HEAD_SIDE + 1) / 2, 0, HEAD_SIDE + 0.999)
        line = side * HEAD_SIDE + np.arange(HEAD_SIDE)[:, None]
        i, j = down.astype(int), right.astype(int)
        for di, dj in ((0, 0), (0, 1), (1, 0), (1, 1)):
            part = np.abs(1 - di - (down - i)) * np.abs(1 - dj - (right - j))
            np.add.at(matrix, (line, i + di, j + dj), part / HEAD_SIDE)
    return matrix[:, 1:-1, 1:-1].reshape(len(matrix), -1)


heads = np.stack([head_of(seed) for seed in range(5)]).astype(np.float32)
through = jnp.asarray(lines_through())
head_places = jnp.float32(
    np.stack(np.meshgrid(np.arange(HEAD_SIDE), np.arange(HEAD_SIDE), indexing="ij"), 2) / HEAD_SIDE
).reshape(-1, 2)


def lines_loss(layers, told):
    seen, sums = told
    return ((through @ jax.nn.sigmoid(answer(layers, seen))[:, 0] - sums) ** 2).mean() / 2


def scanned(how, spread, pace, head):
    """The picture the network arrives at from the sums along the lines."""
    seen = seen_as(how, spread, head_places)
    layers = start(jax.random.key(0), (seen.shape[1], 256, 256, 256, 1), by_both)
    sums = through @ head.reshape(-1)
    layers = learn(lines_loss, layers, (seen, sums), pace, SCAN_ROUNDS)
    return np.asarray(jax.nn.sigmoid(answer(layers, seen))).reshape(HEAD_SIDE, HEAD_SIDE)


scan_settings = {
    "the place itself": PLAIN,
    "one wave a side": PLAIN,
    **{how: [(spread, 1e-3) for spread in spreads] for how, spreads in SCAN_SPREADS.items()},
}
rows, scans = [], {}
for how, settings in scan_settings.items():
    guesses = {
        one: np.mean([score_of(scanned(how, *one, heads[n]), heads[n]) for n in HEADS_TO_CHOOSE])
        for one in settings
    }
    chosen = max(guesses, key=guesses.get)
    for number in HEADS_TO_SCORE:
        said = scanned(how, *chosen, heads[number])
        rows.append((how, *chosen, number, score_of(said, heads[number])))
        if number == HEADS_TO_SCORE[0]:
            scans[how] = said
scan_runs = pd.DataFrame(rows, columns=["the network sees", "spread", "step size", "head", "score"])
scan_runs.groupby("the network sees", sort=False)[["spread", "step size", "score"]].mean()
```

**Output**

| the network sees | spread | step size | score |
| --- | --- | --- | --- |
| the place itself | 0 | 0.001 | 19.21 |
| one wave a side | 0 | 0.01 | 29.55 |
| bell-shaped waves | 3 | 0.001 | 32.79 |
| waves along the sides | 4 | 0.001 | 30.29 |

## What the networks paint

<sub>**kind** python</sub>

```python
# @name What the networks paint
def draw_painted():
    plt.style.use("strata")
    hows = list(dict.fromkeys(painted_runs["the network sees"]))
    fig, axes = plt.subplots(3, len(hows) + 1, figsize=(13, 8), layout="constrained")
    first = {
        "photos": all_pictures["photos"][TO_SCORE[0]],
        "text": all_pictures["text"][TO_SCORE[0]],
        "heads": heads[HEADS_TO_SCORE[0]],
    }
    for line, (kind, truth) in zip(axes, first.items(), strict=True):
        for axis, how in zip(line, [*hows, None], strict=True):
            said = truth if how is None else scans[how] if kind == "heads" else paintings[kind, how]
            look = {"cmap": "gray", "vmax": 0.5} if kind == "heads" else {}
            axis.imshow(np.clip(said, 0, 1), vmin=0, **look)
            axis.set(xticks=[], yticks=[])
            if kind == "photos":
                axis.set_title(how or "the truth")
            if how:
                truth_there = truth if kind == "heads" else truth[1::2, 1::2]
                there = said if kind == "heads" else said[1::2, 1::2]
                axis.set_xlabel(f"{score_of(there, truth_there):.1f}")
    return fig


draw_painted()
```

![cell output](results/3.png)

## Is it the network, or the waves?

Two questions the paper leaves open. Would a picture program's way of enlarging do as well? And what
if the waves are simply added up, each with one weight, with no network behind them?

## The same without a network

<sub>**kind** python</sub>

```python
# @name The same without a network
# @timeout 10800
# Two plain ways to fill in the points between. One is what picture programs do when they enlarge
# a picture: each missing point is a weighted sum of the 16 shown around it. The other adds up the
# waves the network was given, each with one weight, fitted in one go with a penalty on large
# weights ("ridge"). Its spread and its penalty are chosen on the same two pictures. And so that
# looking at few points a step is not what decides, the network paints again with four times as many.
def enlarged(picture):
    """The points shown, and by cubic curves the points half-way between them, edges repeated."""
    shown = np.pad(picture[::2, ::2], ((1, 2), (1, 2), (0, 0)), mode="edge")
    for _ in range(2):
        shown = (9 * (shown[1:-2] + shown[2:-1]) - shown[:-3] - shown[3:]) / 16
        shown = shown.swapaxes(0, 1)
    return np.clip(shown, 0, 1)


def added_up(spread, penalties, truth, asked_of, through_what=None):
    """Scores of plain sums of the same waves, one for each penalty. `asked_of` holds the places
    whose values are wanted, `truth` what is shown."""
    shown, wanted, right = asked_of
    told = np.asarray(seen_as("bell-shaped waves", spread, jnp.float32(shown)), float)
    asked = np.asarray(seen_as("bell-shaped waves", spread, jnp.float32(wanted)), float)
    if through_what is not None:
        told = through_what @ told
    middle = truth.mean(0) if through_what is None else 0.0
    alike, toward = told.T @ told, told.T @ (truth - middle)
    found = []
    for penalty in penalties:
        weights = np.linalg.solve(alike + penalty * np.eye(len(alike)), toward)
        found.append(score_of(np.clip(asked @ weights + middle, 0, 1), right))
    return np.array(found)


PENALTIES = (0.1, 1.0, 10.0, 100.0, 1000.0)
places_shown = np.asarray(grid[::2, ::2]).reshape(-1, 2)
places_between = np.asarray(grid[1::2, 1::2]).reshape(-1, 2)
rows, chosen_sums = [], {}
for kind, pictures in all_pictures.items():

    def summed(number, spread):
        told, right = (pictures[number][n::2, n::2].reshape(-1, 3).astype(float) for n in (0, 1))
        return added_up(spread, PENALTIES, told, (places_shown, places_between, right))

    guesses = {
        spread: np.mean([summed(number, spread) for number in TO_CHOOSE], 0)
        for spread in (1, 2, 3, 4, *SPREADS["bell-shaped waves"])
    }
    spread = max(guesses, key=lambda s: guesses[s].max())
    penalty = int(guesses[spread].argmax())
    chosen_sums[kind] = spread, PENALTIES[penalty]
    settings = chosen_settings[kind, "bell-shaped waves"]
    for number in TO_SCORE:
        between = pictures[number][1::2, 1::2]
        rows.append((kind, "enlarged", number, score_of(enlarged(pictures[number]), between)))
        rows.append((kind, "the waves added up", number, summed(number, spread)[penalty]))
        said = painted_by(
            "bell-shaped waves", settings[0], pictures[number], settings[1], 4 * AT_ONCE
        )
        rows.append(
            (kind, "the network, more points a step", number, score_of(said[1::2, 1::2], between))
        )

matrix = np.asarray(through, float)
places = np.asarray(head_places)


def summed_scan(number, spread):
    flat = heads[number].reshape(-1, 1).astype(float)
    return added_up(
        spread, np.array(PENALTIES) / 1000, matrix @ flat, (places, places, flat), matrix
    )


guesses = {
    spread: np.mean([summed_scan(number, spread) for number in HEADS_TO_CHOOSE], 0)
    for spread in (0.5, 1, *SCAN_SPREADS["bell-shaped waves"])
}
spread = max(guesses, key=lambda s: guesses[s].max())
penalty = int(guesses[spread].argmax())
chosen_sums["heads"] = spread, PENALTIES[penalty] / 1000
for number in HEADS_TO_SCORE:
    rows.append(("heads", "the waves added up", number, summed_scan(number, spread)[penalty]))
print("spread and penalty of the waves added up:", chosen_sums)
without_runs = pd.DataFrame(rows, columns=["pictures", "how", "number", "score"])
without_runs.groupby(["pictures", "how"], sort=False)["score"].mean().to_frame()
```

**Output**

| pictures | how | score |
| --- | --- | --- |
| photos | enlarged | 25.15 |
| photos | the waves added up | 19.88 |
| photos | the network, more points a step | 24.77 |
| text | enlarged | 24.03 |
| text | the waves added up | 15.09 |
| text | the network, more points a step | 24.44 |
| heads | the waves added up | 18.23 |

```text title="stdout"
spread and penalty of the waves added up: {'photos': (5, 0.1), 'text': (5, 0.1), 'heads': (4, 1.0)}
```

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


EVEN, FADED, SLOWEST = FADING
ends = curve_runs.groupby("the network sees").mean()
leftover = ends["left of the fastest third"]


def theory_near(name):
    """Over the run of each curve: the middle ratio of the error seen to the one foretold,
    whichever way is larger, how well their logs go together, and the ratio at the end."""
    ratios, together, last = [], [], []
    for number in range(4):
        run = learned_curves[name, number]
        seen, theory = run["shown"][1:], run["shown, foretold"][1:]
        ratios.append(np.median(np.maximum(seen / theory, theory / seen)))
        together.append(np.corrcoef(np.log(seen), np.log(theory))[0, 1])
        last.append(max(seen[-1] / theory[-1], theory[-1] / seen[-1]))
    return tuple(float(np.mean(some)) for some in (ratios, together, last))


nearness = {name: theory_near(name) for name in [*FADING, "no waves"]}
by_scale = spread_runs.groupby(["kind", "drawn", "scale"], dropna=False)[["error", "spread"]].mean()
best_drawn = {}
for kind in KINDS:
    for shape in SHAPES:
        some = by_scale.loc[kind, shape]
        best_drawn[kind, shape] = some.loc[some["error"].idxmin()]
best_errors = {k: [best_drawn[k, s]["error"] for s in SHAPES] for k in KINDS}
best_spreads = {k: [best_drawn[k, s]["spread"] for s in SHAPES] for k in KINDS}
all_waves = {k: by_scale.loc[k, "all of them"]["error"].iloc[0] for k in KINDS}
by_curve = {
    (kind, number): some.dropna().set_index(["drawn", "scale"])["error"]
    for (kind, number), some in spread_runs.groupby(["kind", "curve"])
}


def sixteen(kind):
    """The error with 16 waves, their shape and scale chosen on the other curve of the kind."""
    return np.mean([by_curve[kind, n][by_curve[kind, 1 - n].idxmin()] for n in range(CURVES)])


few_waves = {k: sixteen(k) / all_waves[k] for k in KINDS}
worst_spread = {
    k: min(by_scale.loc[k, s]["error"].max() / best_drawn[k, s]["error"] for s in SHAPES)
    for k in KINDS
}
HOWS = ("the place itself", "one wave a side", "waves along the sides", "bell-shaped waves")
painted_means = painted_runs.groupby(["pictures", "the network sees"])["score"].mean()
scan_means = scan_runs.groupby("the network sees")["score"].mean()


def ahead(runs, number):
    """On how many pictures the bell-shaped waves beat those along the sides, and of how many."""
    wide = runs.pivot(index=number, columns="the network sees", values="score")
    return int((wide[HOWS[3]] > wide[HOWS[2]]).sum()), len(wide)


def in_order(scores, wins):
    """Whether no waves, one wave, and many waves come in this order, and the bell-shaped ones
    come last, on average and on all pictures but one at most."""
    plain, one, along, bell = scores
    return [plain < one < min(along, bell), bell > along and wins[0] >= wins[1] - 1]


painted = {kind: [painted_means[kind, how] for how in HOWS] for kind in all_pictures}
scan_scores = [scan_means[how] for how in HOWS]
wins = {
    **{k: ahead(painted_runs[painted_runs["pictures"] == k], "number") for k in all_pictures},
    "heads": ahead(scan_runs, "head"),
}


def written(scores):
    return ", ".join(f"{score:.1f}" for score in scores)


claims = pd.DataFrame(
    [
        (
            "A plain network cannot learn the fast parts of a curve; with waves it can",
            "error left in the fastest third, next to the plain network's, where a tenth is asked for: "
            f"{leftover[FADED] / leftover['no waves']:.2f} with less of the faster waves; not "
            f"counted, {leftover[EVEN] / leftover['no waves']:.4f} with all alike",
            word([leftover[FADED] <= 0.1 * leftover["no waves"]]),
        ),
        (
            "The weights of the waves tune it: too few fast ones underfit, too many overfit",
            "error between the points shown, and on them: "
            + "; ".join(
                f"{name} {ends.loc[name, 'error between them']:.4f} and "
                f"{ends.loc[name, 'error on the points shown']:.1e}"
                for name in FADING
            ),
            word(
                [
                    ends.loc[list(FADING), "error between them"].idxmin() == FADED,
                    ends.loc[list(FADING), "error on the points shown"].idxmin() == EVEN,
                ]
            ),
        ),
        (
            "The theory of wide networks foretells how they learn",
            "middle ratio of the errors, how well their logs go together, and the ratio at the end: "
            + "; ".join(
                f"{name} {r:.2f}, {c:.3f}, {e:.2f}" for name, (r, c, e) in nearness.items()
            ),
            word(r <= 2 and c > 0.95 for r, c, _ in nearness.values()),
        ),
        (
            "How widely the waves spread matters, not the shape they are drawn from",
            "best of the four shapes, largest next to smallest, for each kind of curve: errors "
            + ", ".join(f"{max(e) / min(e):.2f}" for e in best_errors.values())
            + "; spreads "
            + ", ".join(f"{max(s) / min(s):.2f}" for s in best_spreads.values())
            + "; worst spread next to the best, errors "
            + ", ".join(f"{w:.1f}" for w in worst_spread.values()),
            word(
                worst_spread[k] >= 1.5
                and max(best_errors[k]) <= 1.5 * min(best_errors[k])
                and max(best_spreads[k]) <= 2 * min(best_spreads[k])
                for k in KINDS
            ),
        ),
        (
            "Sixteen waves drawn by chance do as well as all of them",
            "shape and spread chosen on the other curve, error next to that with all 512: "
            + ", ".join(f"{few:.2f}" for few in few_waves.values()),
            word(few <= 1.5 for few in few_waves.values()),
        ),
        (
            "On pictures, any waves beat none, and those drawn by chance are best",
            "none, one a side, along the sides, bell-shaped: "
            + "; ".join(f"{kind} {written(scores)}" for kind, scores in painted.items())
            + "; the last ahead on "
            + ", ".join(f"{wins[k][0]} of {wins[k][1]} ({k})" for k in painted),
            word(mark for kind in painted for mark in in_order(painted[kind], wins[kind])),
        ),
        (
            "The same for a scan from a few sides",
            f"made-up heads: {written(scan_scores)}; the last ahead on {wins['heads'][0]} of "
            f"{wins['heads'][1]}",
            word(in_order(scan_scores, wins["heads"])),
        ),
        (
            "The same for solid shapes, resonance scans and views of a scene",
            "too much computing for here",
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
| A plain network cannot learn the fast parts of a curve; with waves it can | error left in the fastest third, next to the plain network's, where a tenth is asked for: 0.17 with less of the faster waves; not counted, 0.0006 with all alike | does not hold |
| The weights of the waves tune it: too few fast ones underfit, too many overfit | error between the points shown, and on them: all waves alike 0.0112 and 8.7e-06; less of the faster ones 0.0081 and 7.7e-04; only the slowest 0.0128 and 8.4e-03 | holds |
| The theory of wide networks foretells how they learn | middle ratio of the errors, how well their logs go together, and the ratio at the end: all waves alike 1.21, 1.000, 1.53; less of the faster ones 1.25, 0.999, 1.57; only the slowest 1.29, 0.990, 1.71; no waves 1.01, 0.996, 1.03 | holds |
| How widely the waves spread matters, not the shape they are drawn from | best of the four shapes, largest next to smallest, for each kind of curve: errors 1.03, 1.03, 1.31; spreads 3.64, 1.63, 1.34; worst spread next to the best, errors 1.2, 3.4, 127.2 | in part |
| Sixteen waves drawn by chance do as well as all of them | shape and spread chosen on the other curve, error next to that with all 512: 0.93, 0.85, 1.99 | in part |
| On pictures, any waves beat none, and those drawn by chance are best | none, one a side, along the sides, bell-shaped: photos 19.8, 20.9, 24.4, 24.5; text 14.2, 15.9, 23.0, 23.5; the last ahead on 2 of 6 (photos), 5 of 6 (text) | in part |
| The same for a scan from a few sides | made-up heads: 19.2, 29.5, 30.3, 32.8; the last ahead on 4 of 4 | holds |
| The same for solid shapes, resonance scans and views of a scene | too much computing for here | not tested |

## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. Where this notebook is
not quite like the paper:

- **Small heads.** The scans are of heads 64 points a side, not 512. With 20 sides and 64 lines, the
  sums say more about a small head than they do about a big one.
- **Other pictures.** Six photos of the Kodak set in place of 16 from DIV2K, and text and heads
  drawn by the notebook from the paper's description.
- **Learning in batches.** Each of the 2,000 steps on photos and text looks at 1,024 of the 65,536
  points shown, where the paper looks at all. Next to a picture program the best way is run again
  with 4,096.
- **Step sizes without many waves** are chosen on pictures held back, like the spreads. With the
  authors' step of 0.01 the plain network fell to all black on the small heads.
- **No solid shapes, resonance scans or views of a scene**, which take a graphics card.

A cell that says *not tested* is one where there was nothing simple to add.

## The main claims, tested

<sub>**kind** python</sub>

```python
# @name The main claims, tested
NOTHING = ("", "not tested")
WHERE = (
    "abstract; section 5; figure 3",
    "section 5; figure 3",
    "sections 4 and 5; figure 3",
    "section 5; figure 4",
    "section 5; figure 4",
    "section 6; table 1",
    "section 6; table 1",
    "section 6; table 1",
)
others = without_runs.groupby(["pictures", "how"])["score"].mean()
AGAIN = "the network, more points a step"
best_painted = {kind: max(*scores, others[kind, AGAIN]) for kind, scores in painted.items()}
BEYOND = {
    5: (
        "with four times as many points a step, do they beat a picture program's enlarging? "
        + "; ".join(
            f"{kind} {best_painted[kind]:.1f} and {others[kind, 'enlarged']:.1f}"
            for kind in all_pictures
        ),
        word(best_painted[kind] > others[kind, "enlarged"] for kind in all_pictures),
    ),
    6: (
        "is the network needed, or do the same waves added up do as well? "
        + "; ".join(
            f"{kind} {best:.1f} and {others[kind, 'the waves added up']:.1f}"
            for kind, best in {**best_painted, "heads": max(scan_scores)}.items()
        ),
        word(
            best > others[kind, "the waves added up"] + 1
            for kind, best in {**best_painted, "heads": max(scan_scores)}.items()
        ),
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
| A plain network cannot learn the fast parts of a curve; with waves it can | abstract; section 5; figure 3 | error left in the fastest third, next to the plain network's, where a tenth is asked for: 0.17 with less of the faster waves; not counted, 0.0006 with all alike | does not hold |  | not tested |
| The weights of the waves tune it: too few fast ones underfit, too many overfit | section 5; figure 3 | error between the points shown, and on them: all waves alike 0.0112 and 8.7e-06; less of the faster ones 0.0081 and 7.7e-04; only the slowest 0.0128 and 8.4e-03 | holds |  | not tested |
| The theory of wide networks foretells how they learn | sections 4 and 5; figure 3 | middle ratio of the errors, how well their logs go together, and the ratio at the end: all waves alike 1.21, 1.000, 1.53; less of the faster ones 1.25, 0.999, 1.57; only the slowest 1.29, 0.990, 1.71; no waves 1.01, 0.996, 1.03 | holds |  | not tested |
| How widely the waves spread matters, not the shape they are drawn from | section 5; figure 4 | best of the four shapes, largest next to smallest, for each kind of curve: errors 1.03, 1.03, 1.31; spreads 3.64, 1.63, 1.34; worst spread next to the best, errors 1.2, 3.4, 127.2 | in part |  | not tested |
| Sixteen waves drawn by chance do as well as all of them | section 5; figure 4 | shape and spread chosen on the other curve, error next to that with all 512: 0.93, 0.85, 1.99 | in part |  | not tested |
| On pictures, any waves beat none, and those drawn by chance are best | section 6; table 1 | none, one a side, along the sides, bell-shaped: photos 19.8, 20.9, 24.4, 24.5; text 14.2, 15.9, 23.0, 23.5; the last ahead on 2 of 6 (photos), 5 of 6 (text) | in part | with four times as many points a step, do they beat a picture program's enlarging? photos 24.8 and 25.1; text 24.4 and 24.0 | in part |
| The same for a scan from a few sides | section 6; table 1 | made-up heads: 19.2, 29.5, 30.3, 32.8; the last ahead on 4 of 4 | holds | is the network needed, or do the same waves added up do as well? photos 24.8 and 19.9; text 24.4 and 15.1; heads 32.8 and 18.2 | holds |
| The same for solid shapes, resonance scans and views of a scene | section 6; table 1 | too much computing for here | not tested |  | not tested |

## Use it

- **Add waves whenever a small network learns from places**: points of a picture, a scan, a scene.
  Draw them from a bell, and tune its width on points held back. Nothing else needs tuning as much.
- **Look at the plain way first.** For a picture with missing points, filling in between the known
  ones is quick, and often as good.
- **Other ways to the same end.** [Sitzmann and others, 2020](https://arxiv.org/abs/2006.09661) put
  the waves inside the network. [NeRF](https://arxiv.org/abs/2003.08934), by some of the same
  authors, is where waves along the axes became known.
- **Ready-made.** The authors' [code](https://github.com/tancik/fourier-feature-networks), in JAX.
- **Cite the paper** for the idea: Tancik and others, *Fourier Features Let Networks Learn High
  Frequency Functions in Low Dimensional Domains*, NeurIPS 2020. Cite this notebook for the check.

*Data: the Kodak photos. Text and heads are drawn by the notebook.*
