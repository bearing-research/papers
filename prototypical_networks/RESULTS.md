# Prototypical Networks, rebuilt

Jake Snell, Kevin Swersky and Richard Zemel, NeurIPS 2017
([paper](https://arxiv.org/abs/1703.05175)).

Show someone one letter of an alphabet they never saw, and they will know it again. *Prototypical
Networks for Few-shot Learning* taught networks to do this in the simplest way there is: average the
few examples of each new thing, and give a new drawing the name of the nearest average.

This notebook teaches ten networks on handwritten characters from fifty alphabets, tests them on
characters they never saw, and asks which of the paper's choices matter.

**What came out**

- **The method works as the paper says.** It names 94.8% right among twenty new characters after one
  drawing of each, and 98.7% after five. The paper has 96.0 and 98.9%.
- **It beats matching networks**, the best before it. Much of its lead goes once their cosine is
  multiplied by ten, but not all.
- **Teach with many characters at a time**, more than in the test. Showing just as many drawings as
  in the test matters only when that is one.
- **New alphabets are harder** than new characters of alphabets it has seen, by two points.

That the cosine needs to be multiplied was shown by
[Gidaris and Komodakis (CVPR 2018)](https://arxiv.org/abs/1804.09458) and
[Oreshkin and others (NeurIPS 2018)](https://arxiv.org/abs/1805.10123).

## Handwritten characters from fifty alphabets

<sub>**kind** python</sub>

```python
# @name Handwritten characters from fifty alphabets
# @fetch background https://raw.githubusercontent.com/brendenlake/omniglot/master/python/images_background.zip
# @fetch evaluation https://raw.githubusercontent.com/brendenlake/omniglot/master/python/images_evaluation.zip
import io
import zipfile

import numpy as np
import pandas as pd
from PIL import Image


def read_characters(*files):
    """One row for each character, which twenty people drew once each, and its alphabet. Ink is 1
    and paper 0."""
    found = {}
    for file in files:
        with zipfile.ZipFile(file) as archive:
            for name in sorted(archive.namelist()):
                if name.endswith(".png"):
                    with Image.open(io.BytesIO(archive.read(name))) as drawn:
                        small = drawn.convert("L").resize((28, 28), Image.Resampling.LANCZOS)
                        found.setdefault(name.rsplit("/", 1)[0], []).append(np.asarray(small))
    drawings = 1 - np.array(list(found.values()), np.float32) / 255
    return drawings, np.array([name.split("/")[1] for name in found])


characters, alphabets = read_characters(background, evaluation)
draw = np.random.default_rng(0)
mixed = draw.permutation(len(characters))
taught_on, kept_back = mixed[:1200], mixed[1200:]

# Another split, to see what a new alphabet costs. Of some alphabets, half of the characters are
# for the test. One network never sees these alphabets. The other sees their other half.
strange = draw.permutation(np.unique(alphabets))[:13]
inside = np.flatnonzero(np.isin(alphabets, strange))
inside = draw.permutation(inside)
half = len(inside) // 2
strange_test, strange_seen = inside[:half], inside[half:]
without = draw.permutation(np.flatnonzero(~np.isin(alphabets, strange)))
with_some = np.concatenate([without[len(strange_seen) :], strange_seen])
pd.DataFrame(
    [
        {"characters": name, "how many": len(some), "alphabets": len(set(alphabets[some]))}
        for name, some in (
            ("to learn from", taught_on),
            ("kept back", kept_back),
            ("of strange alphabets, for the test", strange_test),
            ("to learn from, no strange alphabet", without),
            ("to learn from, other characters of theirs too", with_some),
        )
    ]
)
```

**Output**

| characters | how many | alphabets |
| --- | --- | --- |
| to learn from | 1200 | 50 |
| kept back | 423 | 50 |
| of strange alphabets, for the test | 191 | 13 |
| to learn from, no strange alphabet | 1241 | 37 |
| to learn from, other characters of theirs too | 1241 | 50 |

## Name it by the nearest average

A network puts each drawing somewhere in a space of 64 directions. Show it a few
drawings of a new character, and take the average of where they land: that is the character's
**prototype**. A new drawing gets the name of the nearest one. That is the whole method.

It is taught by playing the same game over and over, each time with other characters. **Matching
networks**, the best before it, compare a drawing with each one shown in place of their average, and
by the angle between them (cosine) in place of the distance.

## Name a new character by the nearest average

<sub>**kind** python</sub>

```python
# @name Name a new character by the nearest average
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp


class Lesson(NamedTuple):
    """How a network is taught. In each step it is shown a few drawings of some characters, and has
    to name others of the same characters."""

    kinds: int = 60
    shown: int = 1
    asked: int = 5
    games: int = 1  # how many such games in one step
    nearness: str = "Euclidean"  # or "cosine"
    average: bool = True  # compare with each character's average, or with every drawing shown
    scale: float = 1.0  # what the nearness is multiplied by
    steps: int = 1000


WIDE = 64


def start(key):
    """Four layers of 64 filters, each three by three pixels, with a stretch and a shift."""
    keys = jax.random.split(key, 4)
    net = []
    for n, k in enumerate(keys):
        coming = 9 * (WIDE if n else 1)
        weights = (2 / coming) ** 0.5 * jax.random.normal(k, (3, 3, coming // 9, WIDE))
        net.append((weights, jnp.ones(WIDE), jnp.zeros(WIDE)))
    return net


def halved(x):
    """The largest number of every two by two places."""
    size = x.shape[1] // 2
    x = x[:, : 2 * size, : 2 * size]
    return x.reshape(len(x), size, 2, size, 2, -1).max(axis=(2, 4))


def places(net, x, known=None):
    """Where a network puts each drawing: a point with 64 numbers. Also the means and variances
    that it was leveled with."""
    x, used = x[..., None], []
    for n, (weights, stretch, shift) in enumerate(net):
        x = jax.lax.conv_general_dilated(
            x, weights, (1, 1), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")
        )
        mean, variance = (x.mean((0, 1, 2)), x.var((0, 1, 2))) if known is None else known[n]
        used.append((mean, variance))
        x = halved(jax.nn.relu(stretch * (x - mean) / jnp.sqrt(variance + 1e-5) + shift))
    return x.reshape(len(x), -1), used


def scores_for(shown, asked, lesson):
    """`shown` has one row of points for each character. Gives the log of how likely each drawing
    asked about is to be each character."""
    kinds, each, _ = shown.shape
    points = shown.mean(axis=1) if lesson.average else shown.reshape(kinds * each, -1)
    if lesson.nearness == "Euclidean":
        near = -((asked[:, None] - points[None]) ** 2).sum(axis=2)
    else:
        near = asked @ points.T
        near /= jnp.linalg.norm(asked, axis=1)[:, None] * jnp.linalg.norm(points, axis=1) + 1e-8
    share = jax.nn.log_softmax(lesson.scale * near)
    if lesson.average:
        return share
    return jax.nn.logsumexp(share.reshape(len(asked), kinds, each), axis=2)


@partial(jax.jit, static_argnames="lesson")
def one_step(state, t, x, lesson):
    """One step of Adam. `x` has the drawings of each game, character by character."""
    net, mean, square = state

    def loss(net):
        points, _ = places(net, x.reshape(-1, 28, 28))
        points = points.reshape(lesson.games, lesson.kinds, lesson.shown + lesson.asked, -1)
        which = jnp.repeat(jnp.arange(lesson.kinds), lesson.asked)

        def one_game(some):
            asked = some[:, lesson.shown :].reshape(len(which), -1)
            said = scores_for(some[:, : lesson.shown], asked, lesson)
            return -said[jnp.arange(len(which)), which].mean()

        return jax.vmap(one_game)(points).mean()

    slope = jax.grad(loss)(net)
    mean = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, mean, slope)
    square = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g**2, square, slope)
    size = 0.003 * (1 - t / lesson.steps) * jnp.sqrt(1 - 0.999**t) / (1 - 0.9**t)

    net = jax.tree.map(lambda w, m, v: w - size * m / (jnp.sqrt(v) + 1e-8), net, mean, square)
    return net, mean, square


def turned(drawings, turns):
    """Each character turned by its own number of quarters. A turned one counts as another."""
    out = np.empty_like(drawings)
    for quarter in range(4):
        these = turns == quarter
        out[these] = np.rot90(drawings[these], quarter, axes=(-2, -1))
    return out


def teach(lesson, rows):
    """Teach a network, and keep the means and variances of a thousand drawings like those it
    learned from, so that where it puts a drawing later does not depend on the others."""
    net = start(jax.random.key(0))
    still = jax.tree.map(jnp.zeros_like, net)
    state = (net, still, still)
    draw = np.random.default_rng(0)
    each = lesson.shown + lesson.asked

    def some(kinds, each):
        """So many characters, each turned some way, and so many drawings of each."""
        which = draw.choice(4 * len(rows), kinds, replace=False)
        people = draw.random((kinds, 20)).argsort(axis=1)[:, :each]
        return turned(characters[rows[which // 4][:, None], people], which % 4)

    for t in range(1, lesson.steps + 1):
        games = np.array([some(lesson.kinds, each) for _ in range(lesson.games)])
        state = one_step(state, float(t), games, lesson)
    return state[0], places(state[0], some(250, 4).reshape(-1, 28, 28))[1]
```

## Ten networks

Each is taught in one way, for 1,000 steps, and all are then tested in the same games, with
characters that none of them has seen. Which of the paper's choices matter: the average, the
distance, how many characters are in a game, how many drawings are shown of each?

## The paper's way, and matching networks

<sub>**kind** python</sub>

```python
# @name The paper's way, and matching networks
# @timeout 7200
from concurrent.futures import ThreadPoolExecutor


def teach_all(lessons):
    """Four networks at a time, one on each core."""
    with ThreadPoolExecutor(4) as pool:
        found = pool.map(lambda one: teach(*one), lessons.values())
        return dict(zip(lessons, found, strict=True))


PROTO = Lesson()
MATCH = Lesson(nearness="cosine", average=False)
RIVALS = {
    "prototypes, 1 shown": (PROTO, taught_on),
    "prototypes, 5 shown": (PROTO._replace(shown=5), taught_on),
    "matching, 1 shown": (MATCH, taught_on),
    "matching, 5 shown": (MATCH._replace(shown=5), taught_on),
}
rivals = teach_all(RIVALS)
print(f"{len(rivals)} networks taught")
```

```text title="stdout"
4 networks taught
```

## Fewer kinds, another distance, another scale

<sub>**kind** python</sub>

```python
# @name Fewer kinds, another distance, another scale
# @timeout 7200
CHOICES = {
    "prototypes, taught with 5 kinds": (PROTO._replace(kinds=5, games=12), taught_on),
    "prototypes by cosine, 5 shown": (PROTO._replace(nearness="cosine", shown=5), taught_on),
    "matching, cosine times 10, 1 shown": (MATCH._replace(scale=10.0), taught_on),
    "matching, cosine times 10, 5 shown": (MATCH._replace(scale=10.0, shown=5), taught_on),
}
choices = teach_all(CHOICES)
print(f"{len(choices)} networks taught")
```

```text title="stdout"
4 networks taught
```

## With and without the alphabets of the test

<sub>**kind** python</sub>

```python
# @name With and without the alphabets of the test
# @timeout 7200
STRANGERS = {
    "no strange alphabet": (PROTO, without),
    "other characters of theirs too": (PROTO, with_some),
}
strangers_met = teach_all(STRANGERS)
LESSONS = RIVALS | CHOICES | STRANGERS
taught = rivals | choices | strangers_met
print(f"{len(taught)} networks in all")
```

```text title="stdout"
10 networks in all
```

## A thousand tests for each

<sub>**kind** python</sub>

```python
# @name A thousand tests for each
# @timeout 3600
ASKED = 15


def points_of(name, rows):
    """Where a network puts every drawing of these characters, turned each of four ways."""
    net, known = taught[name]
    place = jax.jit(lambda x: places(net, x, known)[0])
    ways = []
    for quarter in range(4):
        some = np.rot90(characters[rows], quarter, axes=(-2, -1)).reshape(-1, 28, 28)
        ways.append(np.concatenate([place(some[n : n + 1000]) for n in range(0, len(some), 1000)]))
    return np.concatenate(ways).reshape(4 * len(rows), 20, -1)


def test(name, kinds, shown, games=1000):
    """The share of drawings named right in each of a thousand games. All networks that are tested
    on the same characters get the same games."""
    points, lesson = put[name], LESSONS[name][0]
    name_them = jax.jit(lambda a, b: scores_for(a, b, lesson).argmax(axis=1))
    draw = np.random.default_rng([kinds, shown])
    right = np.empty(games)
    which = np.repeat(np.arange(kinds), ASKED)
    for game in range(games):
        chosen = draw.choice(len(points), kinds, replace=False)
        people = draw.random((kinds, 20)).argsort(axis=1)[:, : shown + ASKED]
        some = points[chosen[:, None], people]
        asked = some[:, shown:].reshape(len(which), -1)
        right[game] = 100 * (np.asarray(name_them(some[:, :shown], asked)) == which).mean()
    return right


GAMES = ((5, 1), (5, 5), (20, 1), (20, 5))
STRANGE = ("no strange alphabet", "other characters of theirs too")
put = {n: points_of(n, strange_test if n in STRANGE else kept_back) for n in LESSONS}
jobs = [(name, kinds, shown) for name in LESSONS for kinds, shown in GAMES]
with ThreadPoolExecutor(4) as pool:
    results = list(pool.map(lambda job: test(*job), jobs))
games = dict(zip(jobs, results, strict=True))
table = pd.DataFrame(
    [
        {"network": name}
        | {
            f"{kinds} kinds, {shown} shown": games[name, kinds, shown].mean()
            for kinds, shown in GAMES
        }
        for name in LESSONS
    ]
)
table.round(2)
```

**Output**

| network | 5 kinds, 1 shown | 5 kinds, 5 shown | 20 kinds, 1 shown | 20 kinds, 5 shown |
| --- | --- | --- | --- | --- |
| prototypes, 1 shown | 98.27 | 99.62 | 94.78 | 98.66 |
| prototypes, 5 shown | 97.77 | 99.58 | 93.35 | 98.57 |
| matching, 1 shown | 85.56 | 90.25 | 67.89 | 74.44 |
| matching, 5 shown | 84.37 | 88.65 | 65.72 | 71.73 |
| prototypes, taught with 5 kinds | 96.72 | 99.2 | 90.12 | 97.36 |
| prototypes by cosine, 5 shown | 85.26 | 91.58 | 67.3 | 78.32 |
| matching, cosine times 10, 1 shown | 96.27 | 99.06 | 89.33 | 96.97 |
| matching, cosine times 10, 5 shown | 96.04 | 99.23 | 88.8 | 97.42 |
| no strange alphabet | 96.94 | 98.94 | 92.5 | 97.03 |
| other characters of theirs too | 98.13 | 99.61 | 94.46 | 98.45 |

## Twenty characters, one drawing each

<sub>**kind** python</sub>

```python
# @name Twenty characters, one drawing each
import matplotlib.pyplot as plt


def draw_bars():
    plt.style.use("strata")
    fig, ax = plt.subplots(figsize=(9, 4.2), layout="constrained")
    names = list(LESSONS)[:8]
    for place, (shown, color) in enumerate(((1, "C0"), (5, "C2"))):
        ends = [games[name, 20, shown] for name in names]
        error = [2 * one.std() / len(one) ** 0.5 for one in ends]
        ax.barh(
            np.arange(len(names)) + 0.38 * place - 0.19,
            [100 - one.mean() for one in ends],
            0.36,
            xerr=error,
            color=color,
            label=f"{shown} drawing{'s' if shown > 1 else ''} shown of each",
        )
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlabel("new drawings named wrong, %, among 20 new characters")
    ax.legend()
    return fig


draw_bars()
```

![cell output](results/1.png)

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


def ahead(better, worse, kinds, shown):
    """How much more one network names right than another in the same games, and the standard
    error of that. It tells how much the games vary, not how much another start would."""
    gap = games[better, kinds, shown] - games[worse, kinds, shown]
    return gap.mean(), gap.std(ddof=1) / len(gap) ** 0.5


def clearly(gap):
    return gap[0] > 2 * gap[1]


def points(gaps):
    return ", ".join(f"{mean:+.2f} (standard error {error:.2f})" for mean, error in gaps)


def percent(name, kinds, shown):
    return games[name, kinds, shown].mean()


PAPER = {(5, 1): 98.8, (5, 5): 99.7, (20, 1): 96.0, (20, 5): 98.9}
ours = {
    (kinds, shown): percent(f"prototypes, {shown} shown", kinds, shown) for kinds, shown in GAMES
}
over_matching = [
    ahead(f"prototypes, {shown} shown", f"matching, {shown} shown", kinds, shown)
    for kinds, shown in GAMES
]
more_kinds = [
    ahead("prototypes, 1 shown", "prototypes, taught with 5 kinds", kinds, 1) for kinds in (5, 20)
]
same_shown = [
    ahead(f"prototypes, {own} shown", f"prototypes, {other} shown", 20, own)
    for own, other in ((1, 5), (5, 1))
]
claims = pd.DataFrame(
    [
        (
            "It names new characters from one or five examples: 98.8 and 99.7% right among five, "
            "96.0 and 98.9% among twenty",
            ", ".join(f"{right:.1f}" for right in ours.values())
            + "%; to hold, each has to be at most half a point lower",
            word(ours[game] >= PAPER[game] - 0.5 for game in GAMES),
        ),
        (
            "It beats matching networks",
            "points ahead in the same four: " + points(over_matching),
            word(clearly(gap) for gap in over_matching),
        ),
        (
            "It helps to teach with more kinds at a time than in the test",
            "60 in place of 5, as many drawings seen, from one among five and among twenty: "
            + points(more_kinds),
            word(clearly(gap) for gap in more_kinds),
        ),
        (
            "It is best to teach with as many examples of each as in the test",
            "over the other way, among twenty, from one and from five: " + points(same_shown),
            word(mean > 0 for mean, _ in same_shown),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
```

**Output**

| the paper says | here | verdict |
| --- | --- | --- |
| It names new characters from one or five examples: 98.8 and 99.7% right among five, 96.0 and 98.9% among twenty | 98.3, 99.6, 94.8, 98.6%; to hold, each has to be at most half a point lower | in part |
| It beats matching networks | points ahead in the same four: +12.71 (standard error 0.31), +10.93 (standard error 0.27), +26.89 (standard error 0.20), +26.85 (standard error 0.18) | holds |
| It helps to teach with more kinds at a time than in the test | 60 in place of 5, as many drawings seen, from one among five and among twenty: +1.55 (standard error 0.10), +4.67 (standard error 0.09) | holds |
| It is best to teach with as many examples of each as in the test | over the other way, among twenty, from one and from five: +1.43 (standard error 0.06), -0.08 (standard error 0.02) | in part |

## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. Where this notebook is
not quite like the paper:

- **The networks learn for 1,000 steps**, which start three times as large as the paper's and fade
  to nothing. The paper's learn until they stop getting better.
- **This is the second run.** The first had a cheaper network, whose layers looked at every second
  place, and smaller steps. It named 84.6% right among twenty from one drawing. A trial on
  characters to learn from showed that these two were to blame. No mark was changed.
- **Each layer is leveled with the same numbers in every test**, those of a thousand drawings it
  learned from. A network then cannot peek at the other drawings of a test.

- **Each way is taught once.** The standard errors tell how much the games vary, not how much
  another start would, so a lead of a point or less may be chance.

A cell that says *not tested* is one where there was nothing simple to add.

## The main claims, tested

<sub>**kind** python</sub>

```python
# @name The main claims, tested
NOTHING = ("", "not tested")
over_cosine = [
    ahead("prototypes, 1 shown", "matching, 1 shown", 20, 1),
    ahead("prototypes, 5 shown", "prototypes by cosine, 5 shown", 20, 5),
]
over_scaled = [
    ahead(f"prototypes, {shown} shown", f"matching, cosine times 10, {shown} shown", 20, shown)
    for shown in (1, 5)
]
strangers = ahead("other characters of theirs too", "no strange alphabet", 20, 1)


def own(number):
    return claims["the paper says"][number], claims["here"][number], claims["verdict"][number]


MAIN = [
    (
        own(0),
        "abstract; section 3.1; table 1",
        (
            "new alphabets, not only new characters: "
            f"{percent('no strange alphabet', 20, 1):.1f}% among twenty from one, and "
            f"{percent('other characters of theirs too', 20, 1):.1f}% for a network that saw other "
            f"characters of them, apart {points([strangers])}; to hold, surely no more than 2",
            word([strangers[0] + 2 * strangers[1] <= 2]),
        ),
    ),
    (
        own(1),
        "section 3.1; table 1",
        (
            "with the cosine times 10, ahead among twenty from one and from five: "
            + points(over_scaled),
            word(clearly(gap) for gap in over_scaled),
        ),
    ),
    (own(2), "sections 2.6 and 3.1", NOTHING),
    (own(3), "sections 2.6 and 3.1", NOTHING),
    (
        ("Euclidean distance is much better than cosine", *NOTHING),
        "sections 2.6 and 3.2; figure 2",
        (
            "on characters, not photos, ahead among twenty from one and from five: "
            + points(over_cosine),
            word(clearly(gap) for gap in over_cosine),
        ),
    ),
    (("It does best on small photos of 100 things", *NOTHING), "section 3.2; table 2", NOTHING),
    (
        ("With descriptions in place of examples it names birds it never saw", *NOTHING),
        "abstract; section 3.3; table 3",
        NOTHING,
    ),
]
main_claims = pd.DataFrame(
    [(claim, where, *here, *beyond) for (claim, *here), where, beyond in MAIN],
    columns=["main claim", "where", "on its own setup", "there", "beyond it", "beyond"],
)
main_claims
```

**Output**

| main claim | where | on its own setup | there | beyond it | beyond |
| --- | --- | --- | --- | --- | --- |
| It names new characters from one or five examples: 98.8 and 99.7% right among five, 96.0 and 98.9% among twenty | abstract; section 3.1; table 1 | 98.3, 99.6, 94.8, 98.6%; to hold, each has to be at most half a point lower | in part | new alphabets, not only new characters: 92.5% among twenty from one, and 94.5% for a network that saw other characters of them, apart +1.96 (standard error 0.07); to hold, surely no more than 2 | does not hold |
| It beats matching networks | section 3.1; table 1 | points ahead in the same four: +12.71 (standard error 0.31), +10.93 (standard error 0.27), +26.89 (standard error 0.20), +26.85 (standard error 0.18) | holds | with the cosine times 10, ahead among twenty from one and from five: +5.45 (standard error 0.09), +1.15 (standard error 0.03) | holds |
| It helps to teach with more kinds at a time than in the test | sections 2.6 and 3.1 | 60 in place of 5, as many drawings seen, from one among five and among twenty: +1.55 (standard error 0.10), +4.67 (standard error 0.09) | holds |  | not tested |
| It is best to teach with as many examples of each as in the test | sections 2.6 and 3.1 | over the other way, among twenty, from one and from five: +1.43 (standard error 0.06), -0.08 (standard error 0.02) | in part |  | not tested |
| Euclidean distance is much better than cosine | sections 2.6 and 3.2; figure 2 |  | not tested | on characters, not photos, ahead among twenty from one and from five: +26.89 (standard error 0.20), +20.25 (standard error 0.15) | holds |
| It does best on small photos of 100 things | section 3.2; table 2 |  | not tested |  | not tested |
| With descriptions in place of examples it names birds it never saw | abstract; section 3.3; table 3 |  | not tested |  | not tested |

## Use it

- **Start with this when there are few examples of each thing.** It is ten lines on top of any
  network, and a new thing needs no learning, only an average.
- **Mind the scale of the cosine.** If you compare by angle, multiply it, by ten or so, or learn the
  number. Between -1 and 1 a network can never be sure.
- **Test on things that are strange in the way yours will be.** New characters of alphabets it has
  seen are easier than new alphabets.
- **Cite the paper** for the idea: Snell, Swersky and Zemel, *Prototypical Networks for Few-shot
  Learning*, NeurIPS 2017. Cite this notebook for the check.

*Data: [Omniglot](https://github.com/brendenlake/omniglot) of Lake, Salakhutdinov and Tenenbaum.*
