# Model-Agnostic Meta-Learning, rebuilt

Chelsea Finn, Pieter Abbeel and Sergey Levine, ICML 2017
([paper](https://arxiv.org/abs/1703.03400)).

A person who is shown one new letter knows it when they see it again. A neural network usually needs
thousands of examples. *Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks*, known as
MAML, does not teach a network a task. It teaches it a start from which a few examples, and a step
or two of ordinary learning, are enough for the next task.

This notebook does that for three kinds of task: waves, handwritten characters nobody has shown the
network, and a walk to a place that it has to find. Then it asks whether learning to learn was
needed at all.

**What came out**

- **Waves work as in the paper.** Shown five points of a new wave, one step brings the error from
  2.77 to 0.54, and ten steps to 0.30. A start that learned all waves at once stays at 1.98. Shown
  only one half of a wave, the network gets the other half too.
- **It names 96.5% of new characters right after one drawing of each,** and 97.7% after five. The
  paper has 98.7 and 99.9. Our network learned from an eighth as many tasks, and from fewer still
  with five drawings.
- **Without convolutions** it gets 80 and 95%, where the paper has 90 and 97.5. That is ahead of the
  network with a memory after five drawings, but not after one.
- **Leaving out the second derivatives** makes it nearly twice as fast, but costs two points here.
  The paper tried it on small photos, where it cost almost nothing.
- **The walkers do as in the paper:** −13.0, −3.4 and −2.9 after one, two and three steps, against
  its −11.7, −3.3 and −3.2. A fresh one is still at −54 after three. But a start that learned all
  places at once, given a step that suits it, does just as well. In the paper it falls far behind.
- **Much of it needs no learning to learn** *(not in the paper)*. An ordinary network that learned
  to name the old characters, and then compares, gets 93% after one drawing. After five it gets
  98.2%, a little more than MAML does here. That this works well is known from [Chen and
  others](https://arxiv.org/abs/1904.04232) (2019) and [Tian and
  others](https://arxiv.org/abs/2003.11539) (2020).
- **The whole network has to learn, not only its last layer** *(not in the paper)*, if it has
  convolutions: 96.5 against 56%. Without them the last layer is enough. [Raghu and
  others](https://arxiv.org/abs/1909.09157) (2020) found it to be enough with convolutions too.

Not tested: small photos, which come under the terms of ImageNet and need long learning, and running
robots, which need a simulator.

Press **Run All**. The first run downloads 16 MB. The rest takes about an hour on four cores.

## A start that is good for learning

A network needs many examples because it starts from nothing. The paper asks for a better start: one
from which a few examples and a step or two of plain learning are enough. How do you find it? Try it
out. Take a task, take a step on a few examples of it, and see how well that did on others. Then move
the start so that the step would have done better, and go on to the next task.

That is all there is to it, so it works for any network that learns by slopes. This is what *model
agnostic* means. The slope of the start goes through the step itself, so it needs second derivatives.

The first tasks are sine waves, each with its own height and shift. The rival is the usual way: one
network that learned from the same waves, all at once.

## A start that is good for learning

<sub>**kind** python</sub>

```python
# @name A start that is good for learning
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd


class Taught(NamedTuple):
    """How a start is learned, with the paper's settings for waves."""

    rounds: int = 70_000
    tasks: int = 25  # in each round
    shown: int = 10  # points of each wave to learn from, and as many to judge by
    step: float = 0.01


def draw_waves(key, tasks):
    """Sine waves of a height from 0.1 to 5, shifted by up to half a turn."""
    height, shift = jax.random.split(key)
    return jnp.stack(
        [
            jax.random.uniform(height, (tasks,), minval=0.1, maxval=5.0),
            jax.random.uniform(shift, (tasks,), maxval=jnp.pi),
        ],
        axis=1,
    )


def wave(which, x):
    return which[0] * jnp.sin(x - which[1])


def fresh_net(key, sizes=(1, 40, 40, 1)):
    keys = jax.random.split(key, len(sizes) - 1)
    return [
        (0.01**0.5 * jax.random.truncated_normal(k, -2, 2, (a, b)), jnp.zeros(b))
        for k, a, b in zip(keys, sizes, sizes[1:], strict=False)
    ]


def net(weights, x):
    x = x[:, None] if x.ndim == 1 else x
    for w, b in weights[:-1]:
        x = jax.nn.relu(x @ w + b)
    w, b = weights[-1]
    return (x @ w + b)[:, 0]


def error(weights, x, y):
    return jnp.mean((net(weights, x) - y) ** 2)


def adapted(weights, x, y, step, steps=1):
    """What a few steps of plain learning make of a start."""
    for _ in range(steps):
        slope = jax.grad(error)(weights, x, y)
        weights = jax.tree.map(lambda w, s: w - step * s, weights, slope)
    return weights


def after_learning(weights, which, key, how):
    """The error on new points of a wave, after one step on a few others."""
    x, new = jax.random.uniform(key, (2, how.shown), minval=-5.0, maxval=5.0)
    learned = adapted(weights, x, wave(which, x), how.step)
    return error(learned, new, wave(which, new))


def before_learning(weights, which, key, how):
    """The plain way: one network for all waves at once, without a step."""
    x = jax.random.uniform(key, (2 * how.shown,), minval=-5.0, maxval=5.0)
    return error(weights, x, wave(which, x))


def told(weights, which, key, how):
    """What would be possible: a network that is told the height and the shift."""
    x = jax.random.uniform(key, (2 * how.shown,), minval=-5.0, maxval=5.0)
    given = jnp.column_stack([x, jnp.broadcast_to(which, (len(x), 2))])
    return error(weights, given, wave(which, x))


@partial(jax.jit, static_argnums=(1, 2, 3))
def teach(key, goal, how, sizes=(1, 40, 40, 1)):
    """Learn a start: many waves a round, and one step of Adam on the average of `goal`."""
    first, key = jax.random.split(key)
    weights = fresh_net(first, sizes)
    adam = optax.adam(1e-3)

    def a_round(state, key):
        weights, memory = state
        waves, *keys = jax.random.split(key, how.tasks + 1)

        def average(weights):
            some = draw_waves(waves, how.tasks)
            each = jax.vmap(goal, (None, 0, 0, None))(weights, some, jnp.stack(keys), how)
            return each.mean()

        change, memory = adam.update(jax.grad(average)(weights), memory)
        return (optax.apply_updates(weights, change), memory), None

    keys = jax.random.split(key, how.rounds)
    return jax.lax.scan(a_round, (weights, adam.init(weights)), keys)[0][0]


START = jax.random.key(0)
starts = {
    "learned to learn": teach(START, after_learning, Taught()),
    "learned all waves at once": teach(START, before_learning, Taught()),
}
oracle = teach(START, told, Taught(), (3, 40, 40, 1))
```

### A new wave from a few points

Both starts now see waves that are new to them. The plain start chooses the best size for its steps on
other new waves. The error is measured over the whole range.

## A new wave from a few points

<sub>**kind** python</sub>

```python
# @name A new wave from a few points
STEPS, NEW_WAVES = 10, 600
STEP_SIZES = (0.0003, 0.001, 0.003, 0.01, 0.02, 0.05)


@partial(jax.jit, static_argnums=(1, 3, 4))
def learning_curve(weights, shown, step, half=False, waves=NEW_WAVES, seed=1):
    """The error on whole new waves after each step, for each wave. With `half`, all points that it
    learns from lie to the right of the middle."""
    grid = jnp.linspace(-5, 5, 101)

    def one(key):
        which, points = jax.random.split(key)
        which = draw_waves(which, 1)[0]
        x = jax.random.uniform(points, (shown,), minval=0.0 if half else -5.0, maxval=5.0)

        def a_step(weights, _):
            wrong = (net(weights, grid) - wave(which, grid)) ** 2
            return adapted(weights, x, wave(which, x), step), (wrong.mean(), wrong[:50].mean())

        return jax.lax.scan(a_step, weights, None, STEPS + 1)[1]

    return jax.vmap(one)(jax.random.split(jax.random.key(seed), waves))


# Each start gets the size of its steps that does best after ten steps, on waves of their own.
def tuned(weights, shown, half=False):
    ends = {
        step: float(learning_curve(weights, shown, step, half, 300, seed=2)[0][:, -1].mean())
        for step in STEP_SIZES
    }
    return min(ends, key=lambda step: ends[step] if np.isfinite(ends[step]) else np.inf)


rows = []
for name, weights in starts.items():
    for shown, half in ((5, False), (10, False), (20, False), (10, True)):
        step = Taught().step if name == "learned to learn" else tuned(weights, shown, half)
        whole, left = learning_curve(weights, shown, step, half)
        rows += [
            {"start": name, "points": shown, "right half only": half, "size of steps": step}
            | {
                "steps": n,
                "error": float(whole[:, n].mean()),
                "left half": float(left[:, n].mean()),
            }
            for n in range(STEPS + 1)
        ]
curves = pd.DataFrame(rows)
new_waves = draw_waves(jax.random.key(3), NEW_WAVES)
grid = jnp.linspace(-5, 5, 101)
best_possible = np.mean(
    [
        float(error(oracle, jnp.column_stack([grid, jnp.broadcast_to(w, (101, 2))]), wave(w, grid)))
        for w in new_waves[:100]
    ]
)
shown_steps = curves[curves["steps"].isin([0, 1, 10])]
few = shown_steps.pivot_table(
    index=["points", "right half only", "start"], columns="steps", values="error"
)
few.columns = [f"error after {n} steps" for n in few.columns]
print(f"told the height and the shift: {best_possible:.3f}")
few.reset_index().round(2)
```

**Output**

| points | right half only | start | error after 0 steps | error after 1 steps | error after 10 steps |
| --- | --- | --- | --- | --- | --- |
| 5 | False | learned all waves at once | 2.76 | 2.45 | 1.98 |
| 5 | False | learned to learn | 2.77 | 0.54 | 0.3 |
| 10 | False | learned all waves at once | 2.76 | 2.07 | 1.43 |
| 10 | False | learned to learn | 2.77 | 0.32 | 0.1 |
| 10 | True | learned all waves at once | 2.76 | 2.14 | 1.85 |
| 10 | True | learned to learn | 2.77 | 0.5 | 0.35 |
| 20 | False | learned all waves at once | 2.76 | 1.88 | 1.01 |
| 20 | False | learned to learn | 2.77 | 0.2 | 0.04 |

```text title="stdout"
told the height and the shift: 0.001
```

## What a few steps do

<sub>**kind** python</sub>

```python
# @name What a few steps do
import matplotlib.pyplot as plt

plt.style.use("strata")


def one_wave(ax, weights, step, which, x, steps=(0, 1, 10)):
    grid = np.linspace(-5, 5, 200)
    ax.plot(grid, wave(which, grid), color="0.6", lw=4, alpha=0.5, label="the wave")
    for n, color in zip(steps, ("C2", "C1", "C0"), strict=True):
        learned = adapted(weights, x, wave(which, x), step, n)
        name = "the start" if n == 0 else f"after {n} step{'s' * (n > 1)}"
        ax.plot(grid, net(learned, grid), color=color, lw=1.5, label=name)
    ax.scatter(x, wave(which, x), color="black", s=22, zorder=3, label="what it was shown")


sizes = (
    curves[curves["points"] == 10].groupby(["start", "right half only"])["size of steps"].first()
)
fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, sharey=True)
points = {
    "ten points anywhere": np.random.default_rng(4).uniform(-5, 5, 10),
    "ten points in the right half": np.random.default_rng(5).uniform(0, 5, 10),
}
for line, (name, weights) in zip(axes, starts.items(), strict=True):
    for ax, half, (where, x) in zip(line, (False, True), points.items(), strict=True):
        one_wave(ax, weights, sizes[name, half], np.array([3.0, 1.0]), x)
        ax.set_title(f"{name}, {where}", fontsize=10)
axes[0, 0].legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig
```

![cell output](results/1.png)

## Handwritten characters

Omniglot has 1,623 characters from fifty alphabets, each drawn once by twenty people. The task: here
are five new characters, with one drawing of each. Which of the five is this?

The network has four small layers, with convolutions or without, as in the paper. It takes one step
on each task while the start is learned, and three on a new task.

## Handwritten characters from fifty alphabets

<sub>**kind** python</sub>

```python
# @name Handwritten characters from fifty alphabets
# @fetch background https://raw.githubusercontent.com/brendenlake/omniglot/master/python/images_background.zip
# @fetch evaluation https://raw.githubusercontent.com/brendenlake/omniglot/master/python/images_evaluation.zip
import io
import zipfile

from PIL import Image


def read_characters(*files):
    """One row for each character: twenty people drew it once each. Ink is 1 and paper 0."""
    found = {}
    for file in files:
        with zipfile.ZipFile(file) as archive:
            for name in sorted(archive.namelist()):
                if name.endswith(".png"):
                    with Image.open(io.BytesIO(archive.read(name))) as drawn:
                        small = drawn.convert("L").resize((28, 28), Image.Resampling.LANCZOS)
                        found.setdefault(name.rsplit("/", 1)[0], []).append(np.asarray(small))
    return 1 - np.array(list(found.values()), np.float32) / 255


characters = read_characters(background, evaluation)
mixed = np.random.default_rng(0).permutation(len(characters))
taught_on, kept_back = characters[mixed[:1200]], characters[mixed[1200:]]
print(f"{len(taught_on):,} characters to learn from, {len(kept_back)} kept back")
```

```text title="stdout"
1,200 characters to learn from, 423 kept back
```

## Learn a new character from one drawing

<sub>**kind** python</sub>

```python
# @name Learn a new character from one drawing
class Lesson(NamedTuple):
    """A set of characters to tell apart, and how a start for it is learned."""

    kinds: int = 5
    shown: int = 1  # drawings of each to learn from
    asked: int = 1  # and to judge by, while the start is learned
    step: float = 0.4  # by the sum over the kinds, as in the authors' code
    steps: int = 1
    later: int = 3  # steps on characters never seen before
    tasks: int = 4  # in each round
    rounds: int = 60_000
    layers: str = "convolutions"  # or "plain"
    second: bool = True  # with second derivatives
    last_only: bool = False  # only the last layer learns


FLAT = (784, 256, 128, 64, 64)
WIDE = 64


def evenly(key, shape):
    """First numbers for a convolution of three by three, whose nine places are in one row."""
    widest = (6 / (shape[0] + 9 * shape[1])) ** 0.5
    return jax.random.uniform(key, shape, minval=-widest, maxval=widest)


def fresh_reader(key, how):
    """The first numbers are drawn as in the authors' code. With convolutions, those of the last
    layer are large."""
    keys = jax.random.split(key, 5)
    if how.layers == "plain":
        shapes = list(zip(FLAT, FLAT[1:], strict=False))
        draw = jax.nn.initializers.truncated_normal(0.01)
        last = draw(keys[4], (64, how.kinds))
    else:
        shapes, draw = [(9 * (WIDE if n else 1), WIDE) for n in range(4)], evenly
        last = jax.random.normal(keys[4], (64, how.kinds))
    body = [(draw(k, shape), jnp.zeros(shape[1])) for k, shape in zip(keys, shapes, strict=False)]
    return body, (last, jnp.zeros(how.kinds))


def leveled(x):
    """Batch normalization by the drawings at hand, without scales of its own to learn."""
    axes = tuple(range(x.ndim - 1))
    return (x - x.mean(axes)) / jnp.sqrt(x.var(axes) + 1e-3)


def patches(x):
    """Every second place with its eight neighbours, side by side: a convolution is then one
    multiplication, which processors like."""
    x = jnp.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    size = (x.shape[1] - 1) // 2
    return jnp.concatenate(
        [x[:, a : a + 2 * size : 2, b : b + 2 * size : 2] for a in range(3) for b in range(3)],
        axis=-1,
    )


def features(body, x):
    if body[0][0].shape[0] == 784:
        x = x.reshape(len(x), -1)
        for w, b in body:
            x = jax.nn.relu(leveled(x @ w) + b)
        return x
    x = x[..., None]
    for w, b in body:
        x = jax.nn.relu(leveled(patches(x) @ w) + b)
    return x.mean((1, 2))


def scores_for(weights, x):
    body, (w, b) = weights
    return features(body, x) @ w + b


def surprise(weights, x, which):
    scores = jax.nn.log_softmax(scores_for(weights, x))
    return -jnp.mean(jnp.take_along_axis(scores, which[:, None], 1))


def studied(weights, x, which, how, steps):
    """What a few steps on a few drawings make of a start. As in the authors' code, what the
    leveling adds stays as it is."""
    last_size = how.kinds * how.step
    size = 0.0 if how.last_only else last_size
    for _ in range(steps):
        body, last = jax.grad(surprise)(weights, x, which)
        if not how.second:
            body, last = jax.lax.stop_gradient((body, last))
        weights = (
            [(w - size * s, b) for (w, b), (s, _) in zip(weights[0], body, strict=True)],
            jax.tree.map(lambda w, s: w - last_size * s, weights[1], last),
        )
    return weights


def draw_task(key, drawings, how, asked, turned=True):
    """A few characters, each turned by a quarter, a half or not at all, and drawings of each."""
    which, turn, people = jax.random.split(key, 3)
    which = jax.random.choice(which, len(drawings), (how.kinds,), replace=False)
    people = jax.vmap(lambda k: jax.random.permutation(k, 20)[: how.shown + asked])(
        jax.random.split(people, how.kinds)
    )
    some = drawings[which[:, None], people]
    turns = jax.random.randint(turn, (how.kinds,), 0, 4)
    some = jax.vmap(
        lambda one, n: jax.lax.switch(
            n, [partial(jnp.rot90, k=k, axes=(1, 2)) for k in range(4)], one
        )
    )(some, turns)
    names = jnp.repeat(jnp.arange(how.kinds)[:, None], how.shown + asked, 1)
    split = how.shown
    return (
        (some[:, :split].reshape(-1, 28, 28), names[:, :split].ravel()),
        (some[:, split:].reshape(-1, 28, 28), names[:, split:].ravel()),
    )


@partial(jax.jit, static_argnums=(2,))
def teach_reader(key, drawings, how):
    first, key = jax.random.split(key)
    weights = fresh_reader(first, how)
    adam = optax.adam(1e-3)

    def one(weights, key):
        learn_from, judge_by = draw_task(key, drawings, how, how.asked)
        return surprise(studied(weights, *learn_from, how, how.steps), *judge_by)

    def a_round(state, key):
        weights, memory = state
        keys = jax.random.split(key, how.tasks)
        slope = jax.grad(lambda w: jax.vmap(one, (None, 0))(w, keys).mean())(weights)
        change, memory = adam.update(slope, memory)
        return (optax.apply_updates(weights, change), memory), None

    keys = jax.random.split(key, how.rounds)
    return jax.lax.scan(a_round, (weights, adam.init(weights)), keys)[0][0]


@partial(jax.jit, static_argnums=(2, 3))
def right(weights, drawings, how, tasks=600, seed=1):
    """The share of drawings of new characters that are named right, for each task."""

    def one(key):
        learn_from, judge_by = draw_task(key, drawings, how, 20 - how.shown)
        learned = studied(weights, *learn_from, how, how.later)
        return (scores_for(learned, judge_by[0]).argmax(1) == judge_by[1]).mean()

    return 100 * jax.lax.map(one, jax.random.split(jax.random.key(seed), tasks), batch_size=20)
```

## Five new characters at a time

<sub>**kind** python</sub>

```python
# @name Five new characters at a time
# @timeout 7200
from time import perf_counter

# Four tasks in a round, not 32: a round is then more than ten times as fast. With five drawings to
# learn from and convolutions it is still slow, and has fewer rounds.
ROUNDS = {"convolutions": 60_000, "plain": 40_000}
FEWER = 8_000
LESSONS = {
    f"{layers}, {shown} shown": Lesson(
        shown=shown, asked=shown, layers=layers, rounds=ROUNDS[layers]
    )
    for layers in ROUNDS
    for shown in (1, 5)
}
once = "convolutions, 1 shown"
LESSONS["convolutions, 5 shown"] = LESSONS["convolutions, 5 shown"]._replace(rounds=FEWER)
LESSONS[f"{once}, no second derivatives"] = LESSONS[once]._replace(second=False)
old, new = jnp.asarray(taught_on), jnp.asarray(kept_back)
readers, seconds, named = {}, {}, {}
for name, lesson in LESSONS.items():
    began = perf_counter()
    readers[name] = jax.block_until_ready(teach_reader(START, old, lesson))
    # With the few seconds that it takes to translate the code for the processor.
    seconds[name] = (perf_counter() - began) / lesson.rounds
    named[name] = np.asarray(right(readers[name], new, lesson))
    named[f"{name}, only the last layer learns"] = np.asarray(
        right(readers[name], new, lesson._replace(last_only=True))
    )
reading = pd.DataFrame(
    {
        "named right, %": {name: some.mean() for name, some in named.items()},
        "give or take": {n: 1.96 * some.std() / len(some) ** 0.5 for n, some in named.items()},
        "ms a round": {name: 1000 * spent for name, spent in seconds.items()},
    }
).rename_axis("start")
reading.reset_index().round(2)
```

**Output**

| start | named right, % | give or take | ms a round |
| --- | --- | --- | --- |
| convolutions, 1 shown | 96.54 | 0.29 | 23.21 |
| convolutions, 1 shown, only the last layer learns | 56.46 | 1.03 |  |
| convolutions, 5 shown | 97.72 | 0.2 | 127.7 |
| convolutions, 5 shown, only the last layer learns | 31.56 | 0.71 |  |
| plain, 1 shown | 79.95 | 0.88 | 4.1 |
| plain, 1 shown, only the last layer learns | 79.34 | 0.89 |  |
| plain, 5 shown | 95.46 | 0.52 | 6.61 |
| plain, 5 shown, only the last layer learns | 95.66 | 0.5 |  |
| convolutions, 1 shown, no second derivatives | 94.25 | 0.41 | 12.45 |
| convolutions, 1 shown, no second derivatives, only the last layer learns | 58.88 | 0.92 |  |

### Do we need to learn how to learn?

*(Not in the paper.)* Two ways that never learn how to learn. The first compares the ink. The second
teaches the same network to name all the characters it may learn from, and then compares what its last
layer sees, as [Chen and others](https://arxiv.org/abs/1904.04232) (2019) and [Tian and
others](https://arxiv.org/abs/2003.11539) (2020) did.

The table above has one more test: only the last layer learns the new characters. [Raghu and
others](https://arxiv.org/abs/1909.09157) (2020) found that this is enough, and concluded that MAML
learns good features more than it learns to learn fast. Whether it is so here, the table says.

## Without learning to learn

<sub>**kind** python</sub>

```python
# @name Without learning to learn
# @timeout 3600
def ordinary(drawings, rounds=3_000, at_once=128):
    """A network of the same shape that just learns to name every character, each quarter turn of
    it as one more."""
    kinds = 4 * len(drawings)
    how = Lesson(kinds=kinds)
    adam = optax.adam(optax.cosine_decay_schedule(2e-3, rounds))

    @jax.jit
    def teach(weights, key):
        def a_round(state, key):
            weights, memory = state
            which, person = jax.random.split(key)
            which = jax.random.randint(which, (at_once,), 0, kinds)
            person = jax.random.randint(person, (at_once,), 0, 20)
            some = drawings[which // 4, person]
            turned = jnp.stack([jnp.rot90(some, k, (1, 2)) for k in range(4)])
            some = turned[which % 4, jnp.arange(at_once)]
            slope = jax.grad(surprise)(weights, some, which)
            change, memory = adam.update(slope, memory)
            return (optax.apply_updates(weights, change), memory), None

        return jax.lax.scan(a_round, (weights, adam.init(weights)), jax.random.split(key, rounds))[
            0
        ]

    # The authors' large last layer would get in the way of naming so many.
    body, (last, bias) = fresh_reader(jax.random.key(0), how)
    return teach((body, (last / 100, bias)), jax.random.key(1))[0][0]


def by_nearest(view, drawings, how, tasks=600, seed=1):
    """The same new tasks. The answer is the nearest character, by the average of what was shown."""

    @jax.jit
    def one(key):
        (shown, _), (x, which) = draw_task(key, drawings, how, 20 - how.shown)
        seen = view(jnp.concatenate([shown, x]))
        seen, asked_of = seen[: len(shown)], seen[len(shown) :]
        middles = jnp.stack([seen[jnp.arange(how.kinds) * how.shown + n] for n in range(how.shown)])
        middles = middles.mean(0)
        middles = middles / jnp.linalg.norm(middles, axis=1, keepdims=True)
        return ((asked_of @ middles.T).argmax(1) == which).mean()

    return 100 * jax.lax.map(one, jax.random.split(jax.random.key(seed), tasks), batch_size=20)


body = ordinary(old)
views = {
    "nearest in ink": lambda x: x.reshape(len(x), -1) / jnp.linalg.norm(x, axis=(1, 2))[:, None],
    "nearest in what an ordinary network sees": lambda x: features(body, x),
}
simple = pd.DataFrame(
    [
        {"way": name, "shown": shown, "named right, %": float(some.mean())}
        for name, view in views.items()
        for shown in (1, 5)
        for some in [by_nearest(view, new, Lesson(shown=shown))]
    ]
)
simple.round(1)
```

**Output**

| way | shown | named right, % |
| --- | --- | --- |
| nearest in ink | 1 | 51.1 |
| nearest in ink | 5 | 70.5 |
| nearest in what an ordinary network sees | 1 | 93.3 |
| nearest in what an ordinary network sees | 5 | 98.2 |

## Walk to a place that nobody tells you

A point starts in the middle of a square and has to go to a place in it. It is not told where. After
each walk it only learns how far away it was at each step. After twenty walks it takes one step of
learning, and tries again.

The start is learned through that step, as before, with one change: what comes after the step has to
be tried out too, so each round walks twice.

## Walk to a place that nobody tells you

<sub>**kind** python</sub>

```python
# @name Walk to a place that nobody tells you
class Walks(NamedTuple):
    """The settings of the authors' code, but for the first step and the rounds."""

    tasks: int = 40  # places in each round
    walks: int = 20  # tries at each place before a step, and after it
    length: int = 100
    step: float = 0.1
    learns: bool = True  # False: one start for all places, without a step
    rounds: int = 60
    trust: float = 0.01  # how far the walkers may change in a round


def fresh_walker(key):
    return fresh_net(key, (2, 100, 100, 2)), jnp.zeros(2)  # where to go, and how surely


def heading(weights, at):
    for w, b in weights[0][:-1]:
        at = jax.nn.relu(at @ w + b)
    w, b = weights[0][-1]
    return at @ w + b


def try_out(weights, goal, key, how):
    """Many walks from the middle. The reward at each step is minus the distance to the goal, which
    the walker is not told. A walk ends when it gets there."""

    def a_step(state, noise):
        at, going = state
        move = heading(weights, at) + jnp.exp(weights[1]) * noise
        new = at + 0.1 * jnp.clip(move, -1, 1)
        away = new - goal[None]
        far = jnp.sqrt((away**2).sum(-1) + 1e-12)
        still = going * (jnp.abs(away) >= 0.01).any(-1)
        return (jnp.where(going[:, None] > 0, new, at), still), (at, move, -far * going, going)

    noise = jax.random.normal(key, (how.length, how.walks, 2))
    begin = (jnp.zeros((how.walks, 2)), jnp.ones(how.walks))
    return jax.lax.scan(a_step, begin, noise)[1]


def worth(at, reward, going):
    """How much better each move went than a simple guess from the place and the time."""

    def back(total, now):
        total = now + 0.99 * total
        return total, total

    total = jax.lax.scan(back, jnp.zeros(reward.shape[1]), reward, reverse=True)[1]
    time = jnp.broadcast_to(jnp.arange(len(at))[:, None, None] / 100, (*at.shape[:2], 1))
    known = jnp.concatenate([at, at**2, time, time**2, time**3, jnp.ones_like(time)], -1)
    known = (known * going[..., None]).reshape(-1, known.shape[-1])
    guess = jnp.linalg.solve(
        known.T @ known + 1e-5 * jnp.eye(known.shape[1]), known.T @ total.ravel()
    )
    better = (total.ravel() - known @ guess).reshape(total.shape)
    middle = (better * going).sum() / going.sum()
    spread = jnp.sqrt((((better - middle) * going) ** 2).sum() / going.sum())
    return jax.lax.stop_gradient((better - middle) / (spread + 1e-8) * going)


def chance(weights, at, move):
    """The logarithm of how likely a move was, up to a constant."""
    away = (move - heading(weights, at)) / jnp.exp(weights[1])
    return -0.5 * (away**2).sum(-1) - weights[1].sum()


def step_from(weights, tried, step):
    at, move, reward, going = tried
    good = worth(at, reward, going)

    def loss(weights):
        return -(chance(weights, at, move) * good).sum() / going.sum()

    return jax.tree.map(lambda w, s: w - step * s, weights, jax.grad(loss)(weights))


def apart(old, new, at, going):
    """How different two walkers are in the same places (Kullback-Leibler)."""
    a, b = jnp.exp(old[1]), jnp.exp(new[1])
    gap = (heading(old, at) - heading(new, at)) ** 2
    each = (new[1] - old[1] + (a**2 + gap) / (2 * b**2) - 0.5).sum(-1)
    return (each * going).sum() / going.sum()


@partial(jax.jit, static_argnums=1)
def teach_walker(key, how):
    """The paper's way: the slope through each walker's own step, and a change of the start just as
    large as trust allows (TRPO)."""
    first, key = jax.random.split(key)
    start, shape = jax.flatten_util.ravel_pytree(fresh_walker(first))

    def moved(flat, before):
        weights = shape(flat)
        return step_from(weights, before, how.step) if how.learns else weights

    def a_round(flat, key):
        places, one, other = jax.random.split(key, 3)
        goals = jax.random.uniform(places, (how.tasks, 2), minval=-0.5, maxval=0.5)
        one, other = jax.random.split(one, how.tasks), jax.random.split(other, how.tasks)
        before = jax.vmap(lambda g, k: try_out(shape(flat), g, k, how))(goals, one)
        olds = jax.vmap(lambda some: moved(flat, some))(before)
        after = jax.vmap(lambda w, g, k: try_out(w, g, k, how))(olds, goals, other)
        at, move, reward, going = after
        good = jax.vmap(worth)(at, reward, going)

        def gain_and_change(flat):
            def one(old, before, at, move, going, good):
                new = moved(flat, before)
                likelier = jnp.exp(chance(new, at, move) - chance(old, at, move))
                return (likelier * good).sum() / going.sum(), apart(old, new, at, going)

            gain, change = jax.vmap(one)(olds, before, at, move, going, good)
            return gain.mean(), change.mean()

        slope = jax.grad(lambda f: gain_and_change(f)[0])(flat)
        change_slope = jax.grad(lambda f: gain_and_change(f)[1])
        _, bend = jax.linearize(change_slope, flat)
        way, _ = jax.scipy.sparse.linalg.cg(lambda v: bend(v) + 1e-2 * v, slope, maxiter=10)
        way = way * jnp.sqrt(2 * how.trust / jnp.maximum(way @ bend(way), 1e-12))
        sizes = 0.8 ** jnp.arange(15)
        gains, changes = jax.lax.map(lambda size: gain_and_change(flat + size * way), sizes)
        fine = (gains > gain_and_change(flat)[0]) & (changes <= how.trust)
        size = jnp.where(fine.any(), sizes[jnp.argmax(fine)], 0.0)
        return flat + size * way, (reward.sum(1).mean(), size)

    flat, seen = jax.lax.scan(a_round, start, jax.random.split(key, how.rounds))
    return shape(flat), seen


@partial(jax.jit, static_argnums=(1,))
def adapting(weights, how, step, places=100, steps=4, seed=5):
    """What new places bring after each step: the total reward of a walk, on average."""

    def one(key):
        place, key = jax.random.split(key)
        goal = jax.random.uniform(place, (2,), minval=-0.5, maxval=0.5)

        def a_step(weights, now):
            n, key = now
            tried = try_out(weights, goal, key, how)
            size = jnp.where(n == 0, step, step / 2)
            return step_from(weights, tried, size), tried[2].sum(0).mean()

        return jax.lax.scan(a_step, weights, (jnp.arange(steps), jax.random.split(key, steps)))[1]

    return jax.lax.map(one, jax.random.split(jax.random.key(seed), places), batch_size=20)
```

## Three walkers, and a step or three

<sub>**kind** python</sub>

```python
# @name Three walkers, and a step or three
# @timeout 3600
walkers, along = {}, {}
for name, how in {
    "learned to learn": Walks(),
    "learned all places at once": Walks(learns=False),
}.items():
    walkers[name], along[name] = teach_walker(jax.random.key(0), how)
walkers["fresh"] = fresh_walker(jax.random.key(1))


# As in the paper, new places get 40 walks for each step, twice as many as in the learning.
TRIED = Walks(walks=40)


# The other two get the size of their steps that does best after three, at places of their own.
def tuned_walker(weights):
    sizes = (0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0)
    ends = {size: float(adapting(weights, TRIED, size, seed=6)[:, 3].mean()) for size in sizes}
    return max(ends, key=lambda size: ends[size] if np.isfinite(ends[size]) else -np.inf)


rows = []
for name, weights in walkers.items():
    size = Walks().step if name == "learned to learn" else tuned_walker(weights)
    after = adapting(weights, TRIED, size).mean(0)
    rows.append(
        {"start": name, "first step": size} | {f"after {n}": float(r) for n, r in enumerate(after)}
    )
rows.append(
    {"start": "the paper's", "first step": 0.1}
    | dict(zip([f"after {n}" for n in range(4)], (-40.41, -11.68, -3.33, -3.23), strict=True))
)
walks = pd.DataFrame(rows)
walks.round(1)
```

**Output**

| start | first step | after 0 | after 1 | after 2 | after 3 |
| --- | --- | --- | --- | --- | --- |
| learned to learn | 0.1 | -38.7 | -13 | -3.4 | -2.9 |
| learned all places at once | 0.2 | -38.8 | -12.5 | -3.3 | -2.7 |
| fresh | 2 | -69 | -76.6 | -56.5 | -54.4 |
| the paper's | 0.1 | -40.4 | -11.7 | -3.3 | -3.2 |

## The way there, after each step

<sub>**kind** python</sub>

```python
# @name The way there, after each step
goal = jnp.array([-0.3, 0.4])
fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharex=True, sharey=True)
for ax, (name, weights) in zip(axes, walkers.items(), strict=True):
    size = float(walks.set_index("start")["first step"][name])
    for n, color in enumerate(("C2", "C1", "C0")):
        tried = try_out(weights, goal, jax.random.key(n), Walks())
        at, going = np.array(tried[0]), np.array(tried[3])
        at[going == 0] = np.nan
        ax.plot(*at[:, 0].T, color=color, lw=1.2, label=f"after {n} step{'s' * (n != 1)}")
        weights = step_from(weights, tried, size if n == 0 else size / 2)
    ax.scatter(*goal, marker="*", s=150, color="black", zorder=3, label="the place")
    ax.set_title(name, fontsize=10)
axes[0].legend(fontsize=8)
fig.tight_layout()
fig
```

![cell output](results/2.png)

```text title="stderr"
Arrow serialization of 'axes' (ndarray) failed (Could not convert <Axes: title={'center': 'learned to learn'}> with type Axes: did not recognize Python value type when inferring an Arrow data type); falling back to pickle. Downstream cells expecting tabular shape will break.
```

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


def between(values, digits=1):
    return f"{min(values):.{digits}f} to {max(values):.{digits}f}"


wrong = curves.set_index(["start", "points", "right half only", "steps"])
OURS, PLAIN = starts
cases = [(5, False), (10, False), (20, False)]


def error_of(start, shown, half, steps, what="error"):
    return wrong.loc[(start, shown, half, steps), what]


share = [
    error_of(OURS, *case, steps) / error_of(PLAIN, *case, steps)
    for case in cases
    for steps in (1, 10)
]
gains = [error_of(OURS, *case, 10) / error_of(OURS, *case, 1) for case in cases]
left = [error_of(start, 10, True, 10, "left half") for start in (OURS, PLAIN)]
mean = {name: some.mean() for name, some in named.items()}
one, five = (mean[f"convolutions, {shown} shown"] for shown in (1, 5))
flat_one, flat_five = (mean[f"plain, {shown} shown"] for shown in (1, 5))
trip = walks.set_index("start")
after = {name: trip.loc[name, ["after 1", "after 2", "after 3"]] for name in walkers}
claims = pd.DataFrame(
    [
        (
            "A start learned this way learns a new wave from a few points; a plain one does not",
            f"its error is {between(share, 2)} times that of the plain start",
            word(ratio <= 1 / 3 for ratio in share),
        ),
        (
            "It goes on getting better with more steps than it was taught for",
            f"after ten steps its error is {between(gains, 2)} times that after one",
            word(ratio < 1 for ratio in gains),
        ),
        (
            "It learned the shape: shown one half of a wave, it gets the other half too",
            f"error in the half it did not see: {left[0]:.2f}, against {left[1]:.2f}",
            word([left[0] <= left[1] / 3]),
        ),
        (
            "It reads new characters as well as methods made for that",
            f"{one:.1f}% right after one drawing and {five:.1f}% after five; the paper has 98.7 "
            "and 99.9, matching nets 98.1 and 98.9",
            word([one >= 97.7, one > 98.1, five >= 98.9, five > 98.9]),
        ),
        (
            "Without convolutions it is still far better than a network with a memory",
            f"{flat_one:.1f} and {flat_five:.1f}%; the paper has 89.7 and 97.5, the network with a "
            "memory 82.8 and 94.9",
            word([flat_one > 82.8, flat_five > 94.9]),
        ),
        (
            "Leaving out the second derivatives costs almost nothing, and is a third faster",
            "the paper tried this on small photos only",
            "not tested",
        ),
        (
            "Walkers adapt to a new place in a few steps, far faster than from a plain start",
            "after one, two and three steps: "
            + "; ".join(
                f"{name} " + ", ".join(f"{total:.1f}" for total in some)
                for name, some in after.items()
            ),
            word((after[OURS] > some).all() for name, some in after.items() if name != OURS),
        ),
        ("It reads small photos, and running robots adapt too", "", "not tested"),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
```

**Output**

| the paper says | here | verdict |
| --- | --- | --- |
| A start learned this way learns a new wave from a few points; a plain one does not | its error is 0.04 to 0.22 times that of the plain start | holds |
| It goes on getting better with more steps than it was taught for | after ten steps its error is 0.20 to 0.56 times that after one | holds |
| It learned the shape: shown one half of a wave, it gets the other half too | error in the half it did not see: 0.59, against 3.01 | holds |
| It reads new characters as well as methods made for that | 96.5% right after one drawing and 97.7% after five; the paper has 98.7 and 99.9, matching nets 98.1 and 98.9 | does not hold |
| Without convolutions it is still far better than a network with a memory | 79.9 and 95.5%; the paper has 89.7 and 97.5, the network with a memory 82.8 and 94.9 | in part |
| Leaving out the second derivatives costs almost nothing, and is a third faster | the paper tried this on small photos only | not tested |
| Walkers adapt to a new place in a few steps, far faster than from a plain start | after one, two and three steps: learned to learn -13.0, -3.4, -2.9; learned all places at once -12.5, -3.3, -2.7; fresh -76.6, -56.5, -54.4 | in part |
| It reads small photos, and running robots adapt too |  | not tested |

## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. No mark was changed.
What differs from the paper, and what was settled later:

- **The readers learned twice.** The first time they had 4,000 rounds of 32 tasks, and first
  weights drawn another way than in the authors' code. They named 94.7% right after one drawing and
  98.1% after five. The numbers here are from a second try, with first weights like the authors' and
  more rounds of fewer tasks.
- **Second derivatives** were on the list as a claim about characters, but the paper left them out
  for small photos only. The test stands under *beyond it*.
- **The rounds.** The readers see 4 tasks in each round, not 32, which makes a round more than ten
  times as fast. With convolutions and one drawing shown they learn for 60,000 rounds, as in the
  paper, with five shown for 8,000, and without convolutions for 40,000. The walkers learn for 60
  rounds, where the paper says up to 500 and the authors' code has 100. They see 40 places in each,
  as in the code; the paper says 20.
- **The size of the steps for characters** is 0.4 times the *sum* over the five characters, as in
  the authors' code. The paper says 0.4 and does not say of what.
- **The reward of the walkers** is minus the distance, as in the authors' code. The paper says minus
  the squared distance, but its numbers fit the distance.
- **Judging a character** uses all other drawings of it, 15 or 19 of each.
- **Five of 1,623 characters at a time.** The paper also has twenty at a time, left out for time.
- **Small photos** need pictures under the terms of ImageNet and long learning. **Running robots**
  need a simulator and long learning too.

A cell that says *not tested* is one that this notebook cannot answer.

## The main claims, tested

<sub>**kind** python</sub>

```python
# @name The main claims, tested
NOTHING = ("", "not tested")
WHERE = (
    "section 5.1; figures 2 and 3",
    "section 5.1; figure 3",
    "section 5.1; figure 2",
    "section 5.2; table 1",
    "section 5.2; table 1",
    "section 5.2; table 1",
    "section 5.3; figure 4; table 4",
    "sections 5.2 and 5.3; table 1; figure 5",
)
plain_view = simple.set_index(["way", "shown"])["named right, %"]
ink, seen = (plain_view[view, 1] for view in views)
last = mean[f"{once}, only the last layer learns"]
light = f"{once}, no second derivatives"
faster = seconds[once] / seconds[light]
BEYOND = {
    0: (
        f"is it fast learning, or good features: {last:.1f}% of characters when only the last "
        f"layer learns, {one:.1f}% when all do",
        word([last >= one - 1]),
    ),
    3: (
        f"is it better than an ordinary network and the nearest character: {one:.1f}% against "
        f"{seen:.1f}%, and {ink:.1f}% in ink alone",
        word([one >= seen + 1]),
    ),
    5: (
        f"on characters: {mean[light]:.1f}% right without them, {one:.1f}% with them, and "
        f"{faster:.1f} times as fast",
        word([mean[light] >= one - 1, faster >= 1.25]),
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
| A start learned this way learns a new wave from a few points; a plain one does not | section 5.1; figures 2 and 3 | its error is 0.04 to 0.22 times that of the plain start | holds | is it fast learning, or good features: 56.5% of characters when only the last layer learns, 96.5% when all do | does not hold |
| It goes on getting better with more steps than it was taught for | section 5.1; figure 3 | after ten steps its error is 0.20 to 0.56 times that after one | holds |  | not tested |
| It learned the shape: shown one half of a wave, it gets the other half too | section 5.1; figure 2 | error in the half it did not see: 0.59, against 3.01 | holds |  | not tested |
| It reads new characters as well as methods made for that | section 5.2; table 1 | 96.5% right after one drawing and 97.7% after five; the paper has 98.7 and 99.9, matching nets 98.1 and 98.9 | does not hold | is it better than an ordinary network and the nearest character: 96.5% against 93.3%, and 51.1% in ink alone | holds |
| Without convolutions it is still far better than a network with a memory | section 5.2; table 1 | 79.9 and 95.5%; the paper has 89.7 and 97.5, the network with a memory 82.8 and 94.9 | in part |  | not tested |
| Leaving out the second derivatives costs almost nothing, and is a third faster | section 5.2; table 1 | the paper tried this on small photos only | not tested | on characters: 94.2% right without them, 96.5% with them, and 1.9 times as fast | in part |
| Walkers adapt to a new place in a few steps, far faster than from a plain start | section 5.3; figure 4; table 4 | after one, two and three steps: learned to learn -13.0, -3.4, -2.9; learned all places at once -12.5, -3.3, -2.7; fresh -76.6, -56.5, -54.4 | in part |  | not tested |
| It reads small photos, and running robots adapt too | sections 5.2 and 5.3; table 1; figure 5 |  | not tested |  | not tested |

## Use it

- **Your own tasks.** Write a function like `after_learning` that draws a task, takes a step and
  says how well it went. `teach` finds the start.
- **Try the simple way first.** Teach an ordinary network on all you have, and compare what its last
  layer sees.
- **Cite the paper** for the idea: Finn, Abbeel and Levine, *Model-Agnostic Meta-Learning for Fast
  Adaptation of Deep Networks*, ICML 2017. Cite this notebook for the check. The authors' code is
  [here](https://github.com/cbfinn/maml).

*Data: [Omniglot](https://github.com/brendenlake/omniglot) of Lake, Salakhutdinov and Tenenbaum, MIT
license.*
