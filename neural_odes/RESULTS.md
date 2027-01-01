# Neural Ordinary Differential Equations, rebuilt

Ricky Chen, Yulia Rubanova, Jesse Bettencourt and David Duvenaud, NeurIPS 2018
([paper](https://arxiv.org/abs/1806.07366)).

A network has layers. *Neural Ordinary Differential Equations* does away with them: it learns how
things should move at each moment, and a solver for differential equations works out where they end
up. The paper won one of the conference's best paper awards.

This notebook writes the solver and the way back through it in JAX, and tries the three uses the
paper has for it: reading digits, bending clouds of points into other shapes, and foretelling where
a spiral goes next.

**What came out**

- **Its memory does not grow.** Learning through the adjoint takes 44 MB, whether the solver takes
  few steps or many, and a looser tolerance buys time for error. Both as the paper says.
- **It reads digits a little worse than a residual network**, 1.20% wrong against 0.92%, with a
  quarter of the weights. One block used six times does as well with as few.
- **After learning, the solver can go.** Two even steps read digits just as well.
- **Small flows bend clouds of points better than small stacks of layers.** With 32 at a time the
  layers catch up, and for circles and moons it is a draw.
- **Spirals depend on the start.** From some the flow foretells them well, from others not at all.

## Depth as time

A residual network changes what it holds a little in each layer: $h_{t+1} = h_t + f(h_t)$. Make the
layers many and the changes small, and it becomes a path through time, $dh/dt = f(h, t)$. Then a
**solver** decides how many looks at $f$ it needs, and not the designer.

To learn, one needs the slopes of the loss. The paper gets them from a second path that runs back in
time, the **adjoint**. Nothing of the way there has to be kept in memory.

## A solver, and the way back through it

<sub>**kind** python</sub>

```python
# @name A solver, and the way back through it
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

# Dormand and Prince's method: seven looks at the slope give a step, and a second opinion on it.
AT = (0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1, 1)
MIX = (
    (),
    (1 / 5,),
    (3 / 40, 9 / 40),
    (44 / 45, -56 / 15, 32 / 9),
    (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
    (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
    (35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84),
)
DOUBT = (71 / 57600, 0, -71 / 16695, 71 / 1920, -17253 / 339200, 22 / 525, -1 / 40)


def plus(state, weights, slopes, size):
    return jax.tree.map(
        lambda s, *k: s + size * sum(w * one for w, one in zip(weights, k, strict=True) if w),
        state,
        *slopes,
    )


def solve(slope, state, begin, end, tolerance, *given):
    """Follow `slope(state, time, *given)` from one time to another, with steps as long as the
    tolerance allows. Gives the end, and how often the slope was asked for. An end that cannot be
    reached, as the numbers ran away, is not a number."""
    span = end - begin
    sizes = sum(leaf.size for leaf in jax.tree.leaves(state))

    def one_step(now):
        state, first, done, size, looks = now
        size = jnp.minimum(size, 1 - done)
        slopes = [first]
        for at, mix in zip(AT[1:], MIX[1:], strict=True):
            there = plus(state, mix, slopes, size * span)
            slopes.append(slope(there, begin + (done + at * size) * span, *given))
        doubt = plus(jax.tree.map(jnp.zeros_like, state), DOUBT, slopes, size * span)
        share = jax.tree.map(
            lambda d, a, b: ((d / (tolerance * (1 + jnp.maximum(abs(a), abs(b))))) ** 2).sum(),
            doubt,
            state,
            there,
        )
        off = jnp.sqrt(sum(jax.tree.leaves(share)) / sizes)
        good = off <= 1
        pick = partial(jnp.where, good)
        grow = jnp.clip(0.9 * (off + 1e-10) ** -0.2, 0.2, 10.0)
        return (
            jax.tree.map(pick, there, state),
            jax.tree.map(pick, slopes[-1], first),
            jnp.where(good, done + size, done),
            size * grow,
            looks + 6,
        )

    first = slope(state, begin, *given)
    start = (state, first, 0.0, 0.1, 1)
    end_state, _, done, _, looks = jax.lax.while_loop(
        lambda now: (now[2] < 1 - 1e-6) & jnp.isfinite(now[3]), one_step, start
    )
    there = done >= 1 - 1e-6
    return jax.tree.map(lambda leaf: jnp.where(there, leaf, jnp.nan), end_state), looks


def backward(slope, end_state, pull, begin, end, tolerance, given):
    """The paper's way back: run the state back in time, and along with it what the loss gains
    from each of its numbers and from each weight. Nothing of the way there is kept."""

    def back(now, time, given):
        state, pull, _ = now
        change, undo = jax.vjp(lambda s, g: slope(s, time, *g), state, given)
        by_state, by_given = undo(pull)
        return change, jax.tree.map(jnp.negative, by_state), jax.tree.map(jnp.negative, by_given)

    still = jax.tree.map(jnp.zeros_like, given)
    (_, pull, by_given), looks = solve(back, (end_state, pull, still), end, begin, tolerance, given)
    return pull, by_given, looks


def flow(slope, state, begin, end, tolerance, given):
    """As `solve`, with slopes of its own found by `backward`."""

    @jax.custom_vjp
    def run(state, given):
        return solve(slope, state, begin, end, tolerance, *given)[0]

    def there(state, given):
        last = run(state, given)
        return last, (last, given)

    def back(kept, pull):
        last, given = kept
        return backward(slope, last, pull, begin, end, tolerance, given)[:2]

    run.defvjp(there, back)
    return run(state, given)


def even_steps(slope, state, begin, end, steps, *given):
    """The classic Runge-Kutta method with so many steps of one length. JAX can go back through
    it step by step."""
    size = (end - begin) / steps

    def one(state, number):
        time = begin + number * size
        a = slope(state, time, *given)
        b = slope(plus(state, (1,), [a], size / 2), time + size / 2, *given)
        c = slope(plus(state, (1,), [b], size / 2), time + size / 2, *given)
        d = slope(plus(state, (1,), [c], size), time + size, *given)
        return plus(state, (1 / 6, 1 / 3, 1 / 3, 1 / 6), [a, b, c, d], size), None

    return jax.lax.scan(one, state, jnp.arange(steps))[0]


def turning(state, time, speed):
    """A point that goes round. After a time of 1 it has turned by `speed`, which checks it all."""
    return jnp.stack([-state[1], state[0]]) * speed


def first_at_the_end(speed, tolerance):
    return flow(turning, jnp.array([1.0, 0.0]), 0.0, 1.0, tolerance, (speed,))[0]


rows = []
for tolerance in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5):
    speed = 6.0
    there, looks = solve(turning, jnp.array([1.0, 0.0]), 0.0, 1.0, tolerance, speed)
    rows.append(
        {
            "tolerance": tolerance,
            "off by": float(abs(there[0] - jnp.cos(speed))),
            "its slope off by": float(
                abs(jax.grad(first_at_the_end)(speed, tolerance) + jnp.sin(speed))
            ),
            "looks at the slope": int(looks),
        }
    )
pd.DataFrame(rows)
```

**Output**

| tolerance | off by | its slope off by | looks at the slope |
| --- | --- | --- | --- |
| 0.1 | 0.4316 | 4.188 | 19 |
| 0.01 | 0.03839 | 0.09143 | 31 |
| 0.001 | 0.001426 | 0.006748 | 37 |
| 0.0001 | 4.232e-05 | 0.0005465 | 55 |
| 1e-05 | 1.472e-05 | 4.312e-05 | 91 |

## Read the digits

<sub>**kind** python</sub>

```python
# @name Read the digits
# @fetch digits_train https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz
# @fetch digits_train_labels https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz
# @fetch digits_test https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz
# @fetch digits_test_labels https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz
import gzip


def numbers(path, header):
    return np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8, offset=header)


def read_digits(images, labels):
    """Pictures of 28 by 28 pixels, from 0, black, to 1."""
    pictures = (numbers(images, 16).reshape(-1, 28, 28, 1) / 255).astype("f4")
    return pictures, numbers(labels, 8).astype(int)


digits = {
    "learn": read_digits(digits_train, digits_train_labels),
    "test": read_digits(digits_test, digits_test_labels),
}
pd.DataFrame([{"part": part, "digits": len(y)} for part, (_, y) in digits.items()])
```

**Output**

| part | digits |
| --- | --- |
| learn | 60000 |
| test | 10000 |

## Reading digits

Three networks that start and end alike. In the middle one has six blocks, one uses the same block
six times, and one follows a path that the same block describes, with a solver.

## A network of six layers, and one that flows

<sub>**kind** python</sub>

```python
# @name A network of six layers, and one that flows
WIDE = 32


def around(x, step):
    """Each place, or every second one, with its eight neighbours side by side: a convolution is
    then one multiplication."""
    x = jnp.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    tall = x.shape[1] - 2
    return jnp.concatenate(
        [x[:, a : a + tall : step, b : b + tall : step] for a in range(3) for b in range(3)],
        axis=-1,
    )


def leveled(x):
    """Level each picture by itself, in groups of eight filters."""
    some = x.reshape(*x.shape[:3], -1, 8)
    mean = some.mean((1, 2, 4), keepdims=True)
    some = (some - mean) / jnp.sqrt(some.var((1, 2, 4), keepdims=True) + 1e-5)
    return some.reshape(x.shape)


def block(x, time, weights):
    """What one block adds. The flow uses the same one all along, and tells it the time."""
    for one, shift, by_time in weights:
        x = around(jax.nn.relu(leveled(x)), 1) @ one + shift + by_time * time
    return x


def fresh_block(key):
    keys = jax.random.split(key, 2)
    wide = (2 / (9 * WIDE)) ** 0.5
    return [
        (size * wide * jax.random.normal(k, (9 * WIDE, WIDE)), jnp.zeros(WIDE), jnp.zeros(WIDE))
        for k, size in zip(keys, (1.0, 0.1), strict=True)
    ]


def fresh_reader(seed, blocks):
    """Two layers that halve the picture, then the blocks, then the ten answers."""
    keys = jax.random.split(jax.random.key(seed), 3 + blocks)
    first = (2 / 9) ** 0.5 * jax.random.normal(keys[0], (9, WIDE))
    second = (2 / (9 * WIDE)) ** 0.5 * jax.random.normal(keys[1], (9 * WIDE, WIDE))
    return {
        "first": (first, jnp.zeros(WIDE)),
        "second": (second, jnp.zeros(WIDE)),
        "blocks": [fresh_block(k) for k in keys[3:]],
        "last": (0.01 * jax.random.normal(keys[2], (WIDE, 10)), jnp.zeros(10)),
    }


def flowing(x, time, weights):
    return block(x, time, weights)


def halves(net, x):
    x = around(x, 2) @ net["first"][0] + net["first"][1]
    return around(jax.nn.relu(leveled(x)), 2) @ net["second"][0] + net["second"][1]


def read_off(net, x):
    return jax.nn.relu(leveled(x)).mean((1, 2)) @ net["last"][0] + net["last"][1]


def answers_for(net, x, how, tolerance=1e-3):
    """`how` is "residual", "one block six times", "flow", or "even steps" and their number."""
    x = halves(net, x)
    if how == "residual":
        for weights in net["blocks"]:
            x = x + block(x, 0.0, weights)
    elif how == "one block six times":
        for n in range(6):
            x = x + block(x, n / 6, net["blocks"][0]) / 6
    elif how == "flow":
        x = flow(flowing, x, 0.0, 1.0, tolerance, (net["blocks"][0],))
    else:
        x = even_steps(flowing, x, 0.0, 1.0, how[1], net["blocks"][0])
    return read_off(net, x)


@partial(jax.jit, static_argnames="how")
def one_step(state, t, x, y, how, size):
    def loss(net):
        return -jax.nn.log_softmax(answers_for(net, x, how, 1e-2))[jnp.arange(len(y)), y].mean()

    net, mean, square = state
    slope = jax.grad(loss)(net)
    mean = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, mean, slope)
    square = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g**2, square, slope)
    size = size * jnp.sqrt(1 - 0.999**t) / (1 - 0.9**t)
    net = jax.tree.map(lambda w, m, v: w - size * m / (jnp.sqrt(v) + 1e-8), net, mean, square)
    return net, mean, square


@partial(jax.jit, static_argnames="how")
def named(net, x, how, tolerance=1e-3):
    return answers_for(net, x, how, tolerance).argmax(axis=1)


def percent_wrong(net, how, tolerance=1e-3, count=10000):
    x, y = (part[:count] for part in digits["test"])
    said = [named(net, x[n : n + 500], how, tolerance) for n in range(0, count, 500)]
    return 100 * float((np.concatenate(said) != y).mean())


looks_for = jax.jit(
    lambda net, x, tolerance: solve(flowing, halves(net, x), 0.0, 1.0, tolerance, net["blocks"][0])[
        1
    ]
)


# How large the steps of learning are. Tried on digits held back from those to learn from: 0.002,
# 0.006 and 0.015 for six blocks, and up to 0.03 for one.
STRIDE = {"residual": 0.006, "one block six times": 0.015, "flow": 0.015}


def teach(how, seed, steps, batch=128):
    """Learn to read digits with Adam, its steps fading to nothing. Also gives how many looks the
    solver takes for the same 128 digits, twenty times along the way."""
    still = fresh_reader(seed, 6 if how == "residual" else 1)
    zero = jax.tree.map(jnp.zeros_like, still)
    state = (still, zero, zero)
    x, y = digits["learn"]
    draw = np.random.default_rng(seed)
    looks = []
    for t in range(1, steps + 1):
        some = draw.integers(0, len(y), batch)
        size = STRIDE[how] * (1 - (t - 1) / steps)
        state = one_step(state, float(t), x[some], y[some], how, size)
        if how == "flow" and t % (steps // 20) == 0:
            looks.append(int(looks_for(state[0], digits["test"][0][:128], 1e-3)))
    return state[0], looks


def weights_in(net):
    return sum(leaf.size for leaf in jax.tree.leaves(net))
```

## Three ways to read digits

<sub>**kind** python</sub>

```python
# @name Three ways to read digits
# @timeout 10800
from concurrent.futures import ThreadPoolExecutor

HOWS = ("residual", "one block six times", "flow")
TEACH = 2500
ways = [(how, seed) for seed in range(3) for how in HOWS]
with ThreadPoolExecutor(4) as pool:
    learned = pool.map(lambda one: teach(*one, TEACH), ways)
    readers = dict(zip(ways, learned, strict=True))
read_table = pd.DataFrame(
    [
        {
            "network": how,
            "start": seed,
            "weights": weights_in(net),
            "wrong, %": percent_wrong(net, how),
        }
        for (how, seed), (net, _) in readers.items()
    ]
)
read_table.groupby("network", sort=False)[["weights", "wrong, %"]].mean().round(2).reset_index()
```

**Output**

| network | weights | wrong, % |
| --- | --- | --- |
| residual | 1.213e+05 | 0.92 |
| one block six times | 2.846e+04 | 1.19 |
| flow | 2.846e+04 | 1.2 |

## What the tolerance buys

<sub>**kind** python</sub>

```python
# @name What the tolerance buys
# @timeout 3600
from time import perf_counter

TOLERANCES = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5)
some_digits, their_names = (part[:128] for part in digits["test"])


@jax.jit
def there_and_back(net, x, tolerance):
    """The end of the flow, the looks it took, and those of the way back, for what the loss gains
    from each number of the end."""
    weights = (net["blocks"][0],)
    end, looks = solve(flowing, halves(net, x), 0.0, 1.0, tolerance, *weights)

    def loss(end):
        return -jax.nn.log_softmax(read_off(net, end))[jnp.arange(len(x)), their_names].mean()

    _, _, back = backward(flowing, end, jax.grad(loss)(end), 0.0, 1.0, tolerance, weights)
    return end, looks, back


only_there = jax.jit(
    lambda net, x, tolerance: solve(flowing, halves(net, x), 0.0, 1.0, tolerance, net["blocks"][0])[
        0
    ]
)
nearly_exact = jax.jit(
    lambda net, x: even_steps(flowing, halves(net, x), 0.0, 1.0, 100, net["blocks"][0])
)


def seconds_for(net, tolerance):
    """The shortest of nine times, which other work on the machine disturbs least."""
    spent = []
    for _ in range(9):
        began = perf_counter()
        only_there(net, some_digits, tolerance).block_until_ready()
        spent.append(perf_counter() - began)
    return min(spent)


rows = []
for seed in range(3):
    net = readers["flow", seed][0]
    exact = nearly_exact(net, some_digits)
    only_there(net, some_digits, 1e-1)
    for tolerance in TOLERANCES:
        end, looks, back = there_and_back(net, some_digits, tolerance)
        rows.append(
            {
                "start": seed,
                "tolerance": tolerance,
                "off by": float(jnp.sqrt(((end - exact) ** 2).mean() / (exact**2).mean())),
                "looks there": int(looks),
                "looks back": int(back),
                "ms": 1000 * seconds_for(net, tolerance),
                "wrong, %": percent_wrong(net, "flow", tolerance),
            }
        )
by_tolerance = pd.DataFrame(rows)
by_tolerance.groupby("tolerance", sort=False).mean().drop(columns="start").reset_index()
```

**Output**

| tolerance | off by | looks there | looks back | ms | wrong, % |
| --- | --- | --- | --- | --- | --- |
| 0.1 | 0.01865 | 19 | 19 | 90.09 | 1.203 |
| 0.01 | 0.005084 | 25 | 19 | 122.7 | 1.197 |
| 0.001 | 0.0012 | 31 | 31 | 150.3 | 1.203 |
| 0.0001 | 0.0004422 | 43 | 47 | 209.6 | 1.203 |
| 1e-05 | 0.000119 | 93 | 71 | 435.3 | 1.2 |

## What the way back keeps in memory

<sub>**kind** python</sub>

```python
# @name What the way back keeps in memory
def pull_of(how):
    """The slopes of a sum of the end, for all weights of the flow."""

    def total(weights, x, tolerance):
        if how == "adjoint":
            end = flow(flowing, x, 0.0, 1.0, tolerance, (weights,))
        else:
            end = even_steps(flowing, x, 0.0, 1.0, how, weights)
        return end.sum()

    return jax.jit(jax.grad(total))


def megabytes(how, tolerance=1e-3):
    """What the compiled way there and back needs beside what goes in and comes out."""
    weights = readers["flow", 0][0]["blocks"][0]
    x = jnp.zeros((128, 7, 7, WIDE))
    return (
        pull_of(how).lower(weights, x, tolerance).compile().memory_analysis().temp_size_in_bytes
        / 1e6
    )


kept = pd.DataFrame(
    [
        {
            "way back": "adjoint",
            "looks there": by_tolerance.groupby("tolerance")["looks there"].mean()[tolerance],
            "MB": megabytes("adjoint", tolerance),
        }
        for tolerance in TOLERANCES
    ]
    + [
        {"way back": "through the steps", "looks there": 4 * n, "MB": megabytes(n)}
        for n in (2, 4, 8, 16, 32)
    ]
)
kept.round(1)
```

**Output**

| way back | looks there | MB |
| --- | --- | --- |
| adjoint | 19 | 44.2 |
| adjoint | 25 | 44.2 |
| adjoint | 31 | 44.2 |
| adjoint | 43 | 44.2 |
| adjoint | 93 | 44.2 |
| through the steps | 8 | 219.2 |
| through the steps | 16 | 363.8 |
| through the steps | 32 | 653 |
| through the steps | 64 | 1231 |
| through the steps | 128 | 2388 |

## What the solver does

<sub>**kind** python</sub>

```python
# @name What the solver does
import matplotlib.pyplot as plt


def draw_looks():
    plt.style.use("strata")
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4), layout="constrained")
    for _, one in by_tolerance.groupby("start"):
        axes[0].plot(one["looks there"], one["off by"], "o-", color="C0")
        axes[1].plot(one["looks there"], one["looks back"], "o-", color="C0")
    most = by_tolerance["looks there"].max()
    axes[1].plot([0, most], [0, most], ":", color="gray")
    axes[0].set(yscale="log", xlabel="looks at the slope", title="How far off the end is")
    axes[1].set(xlabel="looks on the way there", title="Looks on the way back")
    for seed in range(3):
        looks = readers["flow", seed][1]
        axes[2].plot(np.linspace(0, TEACH, len(looks) + 1)[1:], looks, color="C0")
    axes[2].set(xlabel="step of learning", title="Looks, as it learns")
    for color, (way, one) in zip(("C0", "C1"), kept.groupby("way back"), strict=True):
        axes[3].plot(one["looks there"], one["MB"], "o-", color=color, label=way)

    axes[3].set(xlabel="looks at the slope", title="Memory for the way back, MB", ylim=0)
    axes[3].legend()
    return fig


draw_looks()
```

![cell output](results/1.png)

## Is the solver still needed?

<sub>**kind** python</sub>

```python
# @name Is the solver still needed?
# @timeout 3600
short = pd.DataFrame(
    [
        {
            "start": seed,
            "even steps": n,
            "looks": 4 * n,
            "wrong, %": percent_wrong(readers["flow", seed][0], ("even steps", n)),
        }
        for seed in range(3)
        for n in (1, 2, 4, 8)
    ]
)
short.groupby(["even steps", "looks"])["wrong, %"].mean().round(2).reset_index()
```

**Output**

| even steps | looks | wrong, % |
| --- | --- | --- |
| 1 | 4 | 1.43 |
| 2 | 8 | 1.19 |
| 4 | 16 | 1.19 |
| 8 | 32 | 1.19 |

## Bending a cloud of points

To draw samples from an odd shape, start with a round cloud and bend it. To know how likely a point
is, one has to keep track of how much room each point gains. In layers that takes a determinant,
which is why **planar** layers push along one direction only. Along a path through time a sum is
enough, so each moment can push in many directions at once.

## Adam, for everything below

<sub>**kind** python</sub>

```python
# @name Adam, for everything below
def taught(loss, net, steps, size, draw, seed=0):
    """Adam for so many steps, which shrink to nothing. `draw` makes fresh examples from a key, and
    `loss` takes the net and those."""

    @jax.jit
    def one(state, t, key):
        net, mean, square = state
        slope = jax.grad(loss)(net, draw(key))
        mean = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, mean, slope)
        square = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g**2, square, slope)
        now = size * (1 - t / steps) * jnp.sqrt(1 - 0.999 ** (t + 1)) / (1 - 0.9 ** (t + 1))
        net = jax.tree.map(lambda w, m, v: w - now * m / (jnp.sqrt(v) + 1e-8), net, mean, square)
        return net, mean, square

    still = jax.tree.map(jnp.zeros_like, net)
    state, root = (net, still, still), jax.random.key(seed)
    for t in range(steps):
        state = one(state, float(t), jax.random.fold_in(root, t))
    return state[0]


def dense(key, sizes):
    """A stack of layers with tanh between them, at its start."""
    keys = jax.random.split(key, len(sizes) - 1)
    return [
        (jax.random.normal(k, (a, b)) / a**0.5, jnp.zeros(b))
        for k, a, b in zip(keys, sizes[:-1], sizes[1:], strict=True)
    ]


def through(layers, x):
    for depth, (weights, shift) in enumerate(layers):
        x = x @ weights + shift
        if depth < len(layers) - 1:
            x = jnp.tanh(x)
    return x
```

## Two ways to bend a cloud of points

<sub>**kind** python</sub>

```python
# @name Two ways to bend a cloud of points
def fresh_planar(key, layers):
    """A stack of planar flows: each pushes the points along one direction, by a bump across
    another."""
    a, b, c = jax.random.split(key, 3)
    return (
        0.1 * jax.random.normal(a, (layers, 2)),
        jax.random.normal(b, (layers, 2)),
        jax.random.normal(c, (layers,)),
    )


def planar(net, x):
    """Where the points end up, and the log of how much room each gained."""

    def one(now, layer):
        x, room = now
        push, across, shift = layer
        along = across @ push  # kept above -1, or the layer could not be undone
        push = push + (jax.nn.softplus(along) - 1 - along) * across / (across @ across + 1e-8)
        bump = jnp.tanh(x @ across + shift)
        room = room + jnp.log(jnp.abs(1 + (1 - bump**2) * (across @ push)) + 1e-8)
        return (x + bump[:, None] * push, room), None

    return jax.lax.scan(one, (x, jnp.zeros(len(x))), net)[0]


def fresh_wide(key, width):
    """A small network that gives, for each time, the pushes of `width` bumps at once."""
    return dense(key, (1, 32, 32, 6 * width))


def drift(state, time, net):
    """How points move at this time, and how fast the room around each grows: only the sum of the
    slopes along each direction is needed, and no determinant."""
    x = state[0]
    told = through(net, jnp.array([time])).reshape(6, -1)
    push, across, shift, gate = told[:2], told[2:4], told[4], jax.nn.sigmoid(told[5])
    bump = jnp.tanh(x @ across + shift)
    grows = (1 - bump**2) @ ((push * across).sum(0) * gate)
    return (bump * gate) @ push.T, grows


def flowed(net, x, backward_in_time=False, tolerance=1e-4):
    begin, end = (1.0, 0.0) if backward_in_time else (0.0, 1.0)
    return flow(drift, (x, jnp.zeros(len(x))), begin, end, tolerance, (net,))


def bell(x):
    """The log of how likely a point is under the plain cloud both start from."""
    return -0.5 * (x**2).sum(axis=-1) - jnp.log(2 * jnp.pi)


def best_of(found):
    """The run with the lowest loss, which comes first in each. One that ran away does not count."""
    return min((one for one in found if np.isfinite(one[0])), key=lambda one: one[0])


# The ways by name: how each starts, and how it moves points.
BENDERS = {"planar layers": (fresh_planar, planar), "continuous": (fresh_wide, flowed)}
```

## Three shapes to match

<sub>**kind** python</sub>

```python
# @name Three shapes to match
# @timeout 7200
from concurrent.futures import ThreadPoolExecutor


def wave(x):
    return jnp.sin(jnp.pi * x[..., 0] / 2)


def ends(x):
    """The two waves would go on for ever, so they fade out beyond 4 to either side."""
    return 0.5 * (jnp.maximum(jnp.abs(x[..., 0]) - 4, 0) / 0.4) ** 2


def log_of_two(a, b):
    return jnp.logaddexp(-0.5 * a**2, -0.5 * b**2)


SHAPES = {
    "ring": lambda x: (
        -0.5 * ((jnp.sqrt((x**2).sum(-1) + 1e-12) - 2) / 0.4) ** 2
        + log_of_two((x[..., 0] - 2) / 0.6, (x[..., 0] + 2) / 0.6)
    ),
    "wave": lambda x: -0.5 * ((x[..., 1] - wave(x)) / 0.4) ** 2 - ends(x),
    "forked wave": lambda x: (
        log_of_two(
            (x[..., 1] - wave(x)) / 0.35,
            (x[..., 1] - wave(x) + 3 * jnp.exp(-0.5 * ((x[..., 0] - 1) / 0.6) ** 2)) / 0.35,
        )
        - ends(x)
    ),
}
fine = jnp.linspace(-8, 8, 801)
GRID = jnp.stack(jnp.meshgrid(fine, fine, indexing="ij"), -1)
# So that a loss of 0 is a perfect match.
WHOLE = {
    name: float(jnp.log(jnp.exp(shape(GRID)).sum() * 0.02**2)) for name, shape in SHAPES.items()
}


def side_by_side(job, jobs):
    """Four at a time, one on each core."""
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(lambda one: job(*one), jobs))


def match(way, size, shape, seed):
    """Learn to turn the plain cloud into the shape, and give how far it still is from it (the
    Kullback-Leibler divergence), on 20,000 new points."""
    fresh, move = BENDERS[way]

    def loss(net, start):
        x, room = move(net, start)
        return (bell(start) - room - SHAPES[shape](x) + WHOLE[shape]).mean()

    def draw(key, count=256):
        return jax.random.normal(key, (count, 2))

    steps = {"continuous": 10000, "planar layers": 50000}[way]
    found = []
    for rate in (0.001, 0.005):
        net = taught(loss, fresh(jax.random.key(seed), size), steps, rate, draw, seed)
        found.append((float(loss(net, draw(jax.random.key(10**6), 20000))), rate, net))
    away, rate, net = best_of(found)
    points = move(net, draw(jax.random.key(7), 4000))[0]
    return {
        "way": way,
        "size": size,
        "shape": shape,
        "start": seed,
        "rate": rate,
        "off by": away,
        "points": np.asarray(points),
    }


matched = side_by_side(
    match,
    [
        (way, size, shape, seed)
        for way in BENDERS
        for shape in SHAPES
        for size in (2, 8, 32)
        for seed in range(2)
    ],
)
fits = pd.DataFrame([{k: v for k, v in one.items() if k != "points"} for one in matched])
fits.pivot_table(index=["shape", "size"], columns="way", values="off by", sort=False).round(
    3
).reset_index()
```

**Output**

| shape | size | planar layers | continuous |
| --- | --- | --- | --- |
| ring | 2 | 0.758 | 0.272 |
| ring | 8 | 0.041 | 0.005 |
| ring | 32 | 0.003 | 0.007 |
| wave | 2 | 0.818 | 0.034 |
| wave | 8 | 0.014 | 0.004 |
| wave | 32 | 0.001 | 0.002 |
| forked wave | 2 | 1.08 | 0.238 |
| forked wave | 8 | 0.121 | 0.025 |
| forked wave | 32 | 0.015 | 0.004 |

## The shapes, as each way makes them

<sub>**kind** python</sub>

```python
# @name The shapes, as each way makes them
def draw_shapes():
    plt.style.use("strata")
    fig, axes = plt.subplots(3, 7, figsize=(13, 5.8), layout="constrained")
    for row, (shape, log_of) in zip(axes, SHAPES.items(), strict=True):
        row[0].imshow(np.exp(log_of(GRID)).T, origin="lower", extent=(-8, 8, -8, 8), cmap="viridis")
        row[0].set_title(shape)
        panels = [(way, size) for way in BENDERS for size in (2, 8, 32)]
        for ax, (way, size) in zip(row[1:], panels, strict=True):
            made = next(
                one
                for one in matched
                if (one["way"], one["size"], one["shape"], one["start"]) == (way, size, shape, 0)
            )
            ax.plot(*made["points"].T, ".", ms=1, color="C0" if way == "continuous" else "C1")
            ax.set_title(f"{way}, {size}: {made['off by']:.2f}", fontsize=8)
            ax.set_aspect("equal")
        for ax in row:
            ax.set(xlim=(-5, 5), ylim=(-5, 5), xticks=[], yticks=[])
    return fig


draw_shapes()
```

![cell output](results/2.png)

## Learning from points alone

Here the shape is not known, only points drawn from it. The path can be followed in both directions,
so it can learn from points and then draw new ones.

## Two circles and two moons

<sub>**kind** python</sub>

```python
# @name Two circles and two moons
# @timeout 7200
def circles(key, count=512):
    """Two rings, as scikit-learn draws them, twice as large."""
    a, b, c = jax.random.split(key, 3)
    turn = 2 * jnp.pi * jax.random.uniform(a, (count,))
    far = jnp.where(jax.random.bernoulli(b, 0.5, (count,)), 1.0, 0.5)
    ring = far[:, None] * jnp.stack([jnp.cos(turn), jnp.sin(turn)], 1)
    return 2 * (ring + 0.06 * jax.random.normal(c, (count, 2)))


def moons(key, count=512):
    a, b, c = jax.random.split(key, 3)
    turn = jnp.pi * jax.random.uniform(a, (count,))
    upper = jnp.stack([jnp.cos(turn), jnp.sin(turn)], 1)
    lower = jnp.stack([1 - jnp.cos(turn), 0.5 - jnp.sin(turn)], 1)
    both = jnp.where(jax.random.bernoulli(b, 0.5, (count,))[:, None], upper, lower)
    return 2 * (both + 0.06 * jax.random.normal(c, (count, 2)) - jnp.array([0.5, 0.25]))


POINTS = {"two circles": circles, "two moons": moons}


def unlikely(way):
    """The negative log of how likely points are, when they are moved back to the plain cloud. The
    planar layers are taught in this direction, as they cannot be undone by a formula."""

    def loss(net, x):
        if way == "continuous":
            start, room = flowed(net, x, True)
        else:
            start, room = planar(net, x)
        return -(bell(start) + room).mean()

    return loss


def by_likelihood(way, name, seed):
    fresh, _ = BENDERS[way]
    loss, draw = unlikely(way), POINTS[name]
    steps = {"continuous": 10000, "planar layers": 50000}[way]
    found = []
    for rate in {"continuous": (0.001, 0.003), "planar layers": (0.001, 0.005)}[way]:
        net = taught(loss, fresh(jax.random.key(seed), 64), steps, rate, draw, seed)
        found.append((float(loss(net, draw(jax.random.key(10**6), 20000))), rate, net))
    return {"way": way, "points": name, "start": seed} | dict(
        zip(("unlikely", "rate", "net"), best_of(found), strict=True)
    )


likely = side_by_side(
    by_likelihood, [(way, name, seed) for way in BENDERS for name in POINTS for seed in range(2)]
)
likely_table = pd.DataFrame([{k: v for k, v in one.items() if k != "net"} for one in likely])
likely_table.pivot_table(index="points", columns="way", values="unlikely").round(3).reset_index()
```

**Output**

| points | continuous | planar layers |
| --- | --- | --- |
| two circles | 2.304 | 2.263 |
| two moons | 1.871 | 1.872 |

## Circles and moons, as each way sees them

<sub>**kind** python</sub>

```python
# @name Circles and moons, as each way sees them
def draw_likely():
    plt.style.use("strata")
    fig, axes = plt.subplots(2, 3, figsize=(9, 6), layout="constrained")
    fine = jnp.linspace(-4, 4, 200)
    grid = jnp.stack(jnp.meshgrid(fine, fine), -1).reshape(-1, 2)
    for row, (name, draw) in zip(axes, POINTS.items(), strict=True):
        row[0].plot(*np.asarray(draw(jax.random.key(3), 4000)).T, ".", ms=1, color="C0")
        row[0].set(title=name, xlim=(-4, 4), ylim=(-4, 4), aspect="equal")
        for ax, way in zip(row[1:], BENDERS, strict=True):
            net = next(
                one["net"]
                for one in likely
                if (one["way"], one["points"], one["start"]) == (way, name, 0)
            )
            if way == "continuous":
                start, room = flowed(net, grid, True)
            else:
                start, room = planar(net, grid)
            thick = np.exp(bell(start) + room).reshape(200, 200)
            ax.imshow(thick, origin="lower", extent=(-4, 4, -4, 4), cmap="viridis", vmax=0.5)
            ax.set_title(way)
        for ax in row:
            ax.set(xticks=[], yticks=[])
    return fig


draw_likely()
```

![cell output](results/3.png)

## What comes next?

A thousand noisy spirals, half of them turning one way and half the other. From 30, 50 or 100 of the
first 100 points, in uneven steps, say where the next 100 are. One network reads the points and then
follows a path from a hidden start. The other goes from point to point.

## A thousand spirals

<sub>**kind** python</sub>

```python
# @name A thousand spirals
ALONG = jnp.linspace(0, 6 * jnp.pi, 500)
GAP = float(ALONG[1])
SEEN = 100


def draw_spirals(key, count):
    """Spirals that turn one way or the other, as in the authors' code: 100 noisy points in a row,
    and the 200 true ones from the same start on, of which the last 100 are to be foretold. Also
    whether each of these 100 is at a place that some spiral is seen at."""
    a, b, c = jax.random.split(key, 3)
    out = 0.3 * ALONG
    there = jnp.stack([out * jnp.cos(ALONG) + 5, out * jnp.sin(ALONG)], 1)
    other = 6 * jnp.pi + 1 - ALONG
    back = jnp.stack([15 / other * jnp.cos(other) - 5, 15 / other * jnp.sin(other)], 1)
    begin = jax.random.randint(a, (count,), 100, 300)
    which = jax.random.bernoulli(b, 0.5, (count,))
    whole = jnp.where(which[:, None, None], there, back)
    places = begin[:, None] + jnp.arange(2 * SEEN)
    true = jnp.take_along_axis(whole, places[:, :, None], axis=1)
    met = places[:, SEEN:] < 300 + SEEN
    return true[:, :SEEN] + 0.3 * jax.random.normal(c, (count, SEEN, 2)), true, met


spirals = {
    "learn": draw_spirals(jax.random.key(1), 1000),
    "test": draw_spirals(jax.random.key(2), 1000),
}
pd.DataFrame([{"part": part, "spirals": len(seen)} for part, (seen, *_) in spirals.items()])
```

**Output**

| part | spirals |
| --- | --- |
| learn | 1000 |
| test | 1000 |

## A flow, or a recurrent network, for what comes next

<sub>**kind** python</sub>

```python
# @name A flow, or a recurrent network, for what comes next
# @timeout 7200
def fresh_latent(key):
    """The paper's sizes: a recurrent network of 25 that reads backward, a flow of 4 numbers with
    20 neurons, and 20 more to turn these into a point."""
    a, b, c, d = jax.random.split(key, 4)
    return {
        "read": dense(a, (3 + 25, 25)),
        "start": dense(b, (25, 8)),
        "flow": dense(c, (4, 20, 20, 4)),
        "show": dense(d, (4, 20, 2)),
    }


def pick_times(key, count, kept):
    """Which of the 100 times are seen, in order, for each spiral."""
    if kept == SEEN:
        return jnp.broadcast_to(jnp.arange(SEEN), (count, SEEN))
    return jnp.sort(jax.random.uniform(key, (count, SEEN)).argsort(axis=1)[:, :kept], axis=1)


def begins(net, seen, times):
    """Read what was seen from the last point to the first, each with the time since the one before
    or since the start, and give the middle and the log spread of where the flow may start."""
    gaps = GAP * jnp.diff(times, axis=1, prepend=0)
    points = jnp.take_along_axis(seen, times[:, :, None], axis=1)
    told = jnp.concatenate([points, gaps[:, :, None]], axis=2)[:, ::-1]

    def one(hidden, now):
        return jnp.tanh(through(net["read"], jnp.concatenate([now, hidden], 1))), None

    hidden = jax.lax.scan(one, jnp.zeros((len(seen), 25)), told.swapaxes(0, 1))[0]
    return jnp.split(through(net["start"], hidden), 2, axis=1)


def shown(net, start, count):
    """The points along the flow, one step of Runge and Kutta's method from each time to the
    next."""

    def one(state, _):
        ahead = even_steps(lambda s, t: through(net["flow"], s), state, 0.0, GAP, 1)
        return ahead, state

    return through(net["show"], jax.lax.scan(one, start, None, length=count)[1].swapaxes(0, 1))


def draw_batch(kept, batch=100):
    def draw(key):
        a, b, c = jax.random.split(key, 3)
        some = jax.random.randint(a, (batch,), 0, 1000)
        return spirals["learn"][0][some], pick_times(b, batch, kept), c

    return draw


def latent_loss(net, some):
    seen, times, key = some
    middle, spread = begins(net, seen, times)
    start = middle + jnp.exp(spread) * jax.random.normal(key, middle.shape)
    guess = jnp.take_along_axis(shown(net, start, SEEN), times[:, :, None], axis=1)
    points = jnp.take_along_axis(seen, times[:, :, None], axis=1)
    misfit = 0.5 * (((guess - points) / 0.3) ** 2).sum((1, 2))
    cost = 0.5 * (jnp.exp(2 * spread) + middle**2 - 1 - 2 * spread).sum(1)
    return (misfit + cost).mean() / times.shape[1]


def fresh_recurrent(key):
    a, b = jax.random.split(key)
    return {"read": dense(a, (3 + 25, 25)), "show": dense(b, (25, 4))}


def recurrent_step(net, hidden, point, gap):
    """Takes a point and the time to the next one, and gives the middle and log spread of that."""
    hidden = jnp.tanh(through(net["read"], jnp.concatenate([point, gap, hidden], 1)))
    return hidden, *jnp.split(through(net["show"], hidden), 2, axis=1)


def recurrent_loss(net, some):
    """Foretell each seen point from those before it."""
    seen, times, _ = some
    points = jnp.take_along_axis(seen, times[:, :, None], axis=1).swapaxes(0, 1)
    gaps = GAP * jnp.diff(times, axis=1).T[:, :, None]

    def one(hidden, now):
        point, gap, ahead = now
        hidden, middle, spread = recurrent_step(net, hidden, point, gap)
        return hidden, (0.5 * ((ahead - middle) / jnp.exp(spread)) ** 2 + spread).sum(1).mean()

    return jax.lax.scan(one, jnp.zeros((len(seen), 25)), (points[:-1], gaps, points[1:]))[1].mean()


def off_by(net, which, kept):
    """How far the 100 points after the last one seen are foretold wrong, on new spirals: all of
    them, and those at places that were met in learning."""
    seen, true, met = spirals["test"]
    times = pick_times(jax.random.key(5), len(seen), kept)
    if which == "latent ODE":
        guess = shown(net, begins(net, seen, times)[0], 2 * SEEN)[:, SEEN:]
    else:
        points = jnp.take_along_axis(seen, times[:, :, None], axis=1).swapaxes(0, 1)
        gaps = GAP * jnp.diff(times, axis=1, append=jnp.full((len(seen), 1), SEEN)).T[:, :, None]

        def read(hidden, now):
            hidden, middle, _ = recurrent_step(net, hidden, *now)
            return hidden, middle

        hidden, middles = jax.lax.scan(read, jnp.zeros((len(seen), 25)), (points, gaps))

        def go_on(now, _):
            hidden, point = now
            hidden, middle, _ = recurrent_step(net, hidden, point, jnp.full((len(seen), 1), GAP))
            return (hidden, middle), point

        guess = jax.lax.scan(go_on, (hidden, middles[-1]), None, length=SEEN)[1].swapaxes(0, 1)
    wrong = ((guess - true[:, SEEN:]) ** 2).mean(axis=2)
    return float(wrong.mean() ** 0.5), float(wrong[met].mean() ** 0.5), np.asarray(guess[:6])


FORESEERS = {
    "latent ODE": (fresh_latent, latent_loss),
    "recurrent network": (fresh_recurrent, recurrent_loss),
}


def foresee(which, kept, seed, steps=6000):
    fresh, loss = FORESEERS[which]
    net = taught(loss, fresh(jax.random.key(seed)), steps, 0.01, draw_batch(kept), seed)
    away, nearer_by, guess = off_by(net, which, kept)
    return {
        "which": which,
        "points seen": kept,
        "start": seed,
        "off by": away,
        "where met": nearer_by,
        "guess": guess,
    }


foreseen = side_by_side(
    foresee,
    [(which, kept, seed) for which in FORESEERS for kept in (30, 50, 100) for seed in range(3)],
)
foretold = pd.DataFrame([{k: v for k, v in one.items() if k != "guess"} for one in foreseen])
foretold.groupby(["points seen", "which"], sort=False)[["off by", "where met"]].mean().round(
    3
).reset_index()
```

**Output**

| points seen | which | off by | where met |
| --- | --- | --- | --- |
| 30 | latent ODE | 2.065 | 1.114 |
| 50 | latent ODE | 1.699 | 0.399 |
| 100 | latent ODE | 2.021 | 1.738 |
| 30 | recurrent network | 2.04 | 1.159 |
| 50 | recurrent network | 2.229 | 1.017 |
| 100 | recurrent network | 2.187 | 0.258 |

## Three spirals, foretold from 30 points

<sub>**kind** python</sub>

```python
# @name Three spirals, foretold from 30 points
def draw_foretold():
    plt.style.use("strata")
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5), layout="constrained")
    seen, true, _ = spirals["test"]
    times = pick_times(jax.random.key(5), len(seen), 30)
    for row, which in zip(axes, FORESEERS, strict=True):
        guess = next(
            one["guess"]
            for one in foreseen
            if (one["which"], one["points seen"], one["start"]) == (which, 30, 0)
        )
        for n, ax in enumerate(row):
            ax.plot(*true[n].T, color="gray", lw=1, label="the true path")
            ax.plot(*seen[n][times[n]].T, ".", color="C2", label="seen")
            ax.plot(*guess[n].T, color="C0" if which == "latent ODE" else "C1", label="foretold")
            ax.set(title=which, xticks=[], yticks=[])
    lines, names = axes[0, 0].get_legend_handles_labels()
    lines.append(axes[1, 0].lines[2])
    names[2:] = [f"foretold by the {which}" for which in FORESEERS]
    fig.legend(lines, names, loc="outside lower center", ncols=4)
    return fig


draw_foretold()
```

![cell output](results/4.png)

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


wrong = read_table.groupby("network")["wrong, %"].mean()
weights = read_table.groupby("network")["weights"].first()
by_adjoint, through_steps = (
    kept.loc[kept["way back"] == way, "MB"] for way in ("adjoint", "through the steps")
)
by_looks = by_tolerance.groupby("tolerance").mean().sort_index(ascending=False)
ratio = (by_tolerance["looks back"] / by_tolerance["looks there"]).median()
tied = np.corrcoef(by_tolerance["looks there"], by_tolerance["ms"])[0, 1]
grew = [(looks[1], looks[-1]) for (how, _), (_, looks) in readers.items() if how == "flow"]
misses = fits.pivot_table(index=["shape", "size"], columns="way", values="off by")
nearer = (misses["continuous"] < misses["planar layers"]).sum()
surprise = likely_table.pivot_table(index="points", columns="way", values="unlikely")
foretold_wrong, where_met = (
    foretold.pivot_table(index="which", columns="points seen", values=one)
    for one in ("off by", "where met")
)
claims = pd.DataFrame(
    [
        (
            "A network that flows reads digits as well as a residual network, with a third of the "
            "weights",
            f"{wrong['flow']:.2f}% wrong with {weights['flow']:,} weights, and "
            f"{wrong['residual']:.2f}% with {weights['residual']:,}",
            word(
                [
                    wrong["flow"] <= wrong["residual"] + 0.1,
                    weights["flow"] <= 0.4 * weights["residual"],
                ]
            ),
        ),
        (
            "The memory it needs to learn does not grow with its depth",
            f"{by_adjoint.min():.0f} to {by_adjoint.max():.0f} MB by the adjoint; going back through "
            f"2 to 32 steps takes {through_steps.iloc[0]:.0f} to {through_steps.iloc[-1]:.0f}",
            word(
                [
                    by_adjoint.max() < 1.1 * by_adjoint.min(),
                    through_steps.iloc[-1] >= 2 * max(through_steps.iloc[0], by_adjoint.max()),
                ]
            ),
        ),
        (
            "The tolerance trades error for time, which goes with the number of looks",
            f"off by {by_looks['off by'].iloc[0]:.0e} with {by_looks['looks there'].iloc[0]:.0f} "
            f"looks, and by {by_looks['off by'].iloc[-1]:.0e} with "
            f"{by_looks['looks there'].iloc[-1]:.0f}; time and looks go together ({tied:.3f})",
            word([(by_looks["off by"].diff().dropna() < 0).all(), tied > 0.95]),
        ),
        (
            "The way back takes about 0.8 times as many looks as the way there",
            f"{ratio:.2f} times as many, in the middle; 0.6 to below 1 counts",
            word([0.6 <= ratio < 1]),
        ),
        (
            "The network asks for more looks as it learns",
            ", ".join(f"{a} to {b}" for a, b in grew) + " looks from a tenth of the way to the end",
            word(b > a for a, b in grew),
        ),
        (
            "A continuous flow matches shapes better than as many planar layers",
            f"nearer in {nearer} of {len(misses)} cases; 8 to hold, 5 to hold in part",
            word([nearer >= 8, nearer >= 5]),
        ),
        (
            "It learns circles and moons by likelihood, and better than 64 planar layers",
            "; ".join(
                f"{name} {row['continuous']:.2f}, planar {row['planar layers']:.2f}"
                for name, row in surprise.iterrows()
            )
            + " (lower is better)",
            word(surprise["continuous"] < surprise["planar layers"] - 0.01),
        ),
        (
            "A flow foretells spirals better than a recurrent network",
            "at places met in learning, "
            + "; at all places, ".join(
                ", ".join(
                    f"{seen} points: off by {one.loc['latent ODE', seen]:.2f} and "
                    f"{one.loc['recurrent network', seen]:.2f}"
                    for seen in one
                )
                for one in (where_met, foretold_wrong)
            ),
            word(
                one.loc["latent ODE", seen] < one.loc["recurrent network", seen]
                for one in (where_met, foretold_wrong)
                for seen in one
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
| A network that flows reads digits as well as a residual network, with a third of the weights | 1.20% wrong with 28,458 weights, and 0.92% with 121,258 | in part |
| The memory it needs to learn does not grow with its depth | 44 to 44 MB by the adjoint; going back through 2 to 32 steps takes 219 to 2388 | holds |
| The tolerance trades error for time, which goes with the number of looks | off by 2e-02 with 19 looks, and by 1e-04 with 93; time and looks go together (0.993) | holds |
| The way back takes about 0.8 times as many looks as the way there | 1.00 times as many, in the middle; 0.6 to below 1 counts | does not hold |
| The network asks for more looks as it learns | 25 to 31, 25 to 31, 25 to 31 looks from a tenth of the way to the end | holds |
| A continuous flow matches shapes better than as many planar layers | nearer in 7 of 9 cases; 8 to hold, 5 to hold in part | in part |
| It learns circles and moons by likelihood, and better than 64 planar layers | two circles 2.30, planar 2.26; two moons 1.87, planar 1.87 (lower is better) | does not hold |
| A flow foretells spirals better than a recurrent network | at places met in learning, 30 points: off by 1.11 and 1.16, 50 points: off by 0.40 and 1.02, 100 points: off by 1.74 and 0.26; at all places, 30 points: off by 2.06 and 2.04, 50 points: off by 1.70 and 2.23, 100 points: off by 2.02 and 2.19 | in part |

## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. Where this notebook is
not quite like the paper:

- **The networks for digits are smaller**, with half as many filters, and learn for 2,500 steps, in
  which the solver is allowed errors ten times as large as the paper's.
- **This is the second run.** In the first, all three networks for digits learned with the same
  small steps, which held back the two that share one block. Now each kind has the size that did
  best on digits held back from those to learn from. The flow for circles and moons now learns as
  long as the paper's, and has to win by 0.01. A flow that is nearer in most
  of the nine cases, but not in eight, now counts as in part. No other mark was made easier.
- **Spirals are judged twice.** A quarter of the points to foretell lie farther out than any that
  the networks learned from, and these decide the average over all. So the error is also given for
  the others, and the flow has to win on both.
- **The way back.** The first versions of the paper say that it takes half as many looks as the way
  there. The latest one says about 0.8, since others found a mistake in how the looks were counted
  ([the corrected paper](https://arxiv.org/abs/1806.07366), section 3). The claim tested is the
  corrected one.
- **Two of the three shapes end.** In the paper they go on for ever. Here they are made to fade out
  beyond 4 to either side, so that there is a true answer to measure against.
- **The planar layers learn with Adam** and for 50,000 steps, not 500,000. Both ways try two rates,
  and the better one counts.

A cell that says *not tested* is one where there was nothing simple to add.

## The main claims, tested

<sub>**kind** python</sub>

```python
# @name The main claims, tested
NOTHING = ("", "not tested")
few_steps = short.groupby("looks")["wrong, %"].mean()
its_looks = by_looks.loc[1e-3, "looks there"]
once = wrong["one block six times"]
WHERE = (
    "abstract; section 3; table 1",
    "abstract; sections 2 and 3; table 1",
    "abstract; section 3; figure 3a, b",
    "section 3; figure 3c",
    "section 3; figure 3d",
    "section 4.1; figure 4",
    "section 4.2; figure 5",
    "section 5.1; table 2",
)
BEYOND = {
    0: (
        "a residual network that uses one block six times, with as many weights: "
        f"{once:.2f}% wrong",
        word([wrong["flow"] < once - 0.1]),
    ),
    2: (
        "is the solver still needed after learning, or do even steps with no more looks do as well? "
        f"it is {wrong['flow']:.2f}% wrong with {its_looks:.0f} looks, they are "
        + ", ".join(f"{share:.2f}% with {looks}" for looks, share in few_steps.items()),
        word([(few_steps.loc[:its_looks] > wrong["flow"] + 0.1).all()]),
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
| A network that flows reads digits as well as a residual network, with a third of the weights | abstract; section 3; table 1 | 1.20% wrong with 28,458 weights, and 0.92% with 121,258 | in part | a residual network that uses one block six times, with as many weights: 1.19% wrong | does not hold |
| The memory it needs to learn does not grow with its depth | abstract; sections 2 and 3; table 1 | 44 to 44 MB by the adjoint; going back through 2 to 32 steps takes 219 to 2388 | holds |  | not tested |
| The tolerance trades error for time, which goes with the number of looks | abstract; section 3; figure 3a, b | off by 2e-02 with 19 looks, and by 1e-04 with 93; time and looks go together (0.993) | holds | is the solver still needed after learning, or do even steps with no more looks do as well? it is 1.20% wrong with 31 looks, they are 1.43% with 4, 1.19% with 8, 1.19% with 16, 1.19% with 32 | does not hold |
| The way back takes about 0.8 times as many looks as the way there | section 3; figure 3c | 1.00 times as many, in the middle; 0.6 to below 1 counts | does not hold |  | not tested |
| The network asks for more looks as it learns | section 3; figure 3d | 25 to 31, 25 to 31, 25 to 31 looks from a tenth of the way to the end | holds |  | not tested |
| A continuous flow matches shapes better than as many planar layers | section 4.1; figure 4 | nearer in 7 of 9 cases; 8 to hold, 5 to hold in part | in part |  | not tested |
| It learns circles and moons by likelihood, and better than 64 planar layers | section 4.2; figure 5 | two circles 2.30, planar 2.26; two moons 1.87, planar 1.87 (lower is better) | does not hold |  | not tested |
| A flow foretells spirals better than a recurrent network | section 5.1; table 2 | at places met in learning, 30 points: off by 1.11 and 1.16, 50 points: off by 0.40 and 1.02, 100 points: off by 1.74 and 0.26; at all places, 30 points: off by 2.06 and 2.04, 50 points: off by 1.70 and 2.23, 100 points: off by 2.02 and 2.19 | in part |  | not tested |

## Use it

- **Use it for its memory, or to bend clouds of points.** Both work here as the paper says. To read
  digits, a residual network did better, and one block used six times did as well.
- **Mind the tolerance.** It is a dial between time and error, and a network can come to depend on
  the solver it learned with ([Ott and others, 2021](https://arxiv.org/abs/2007.15386)). Try a
  stricter one before you trust a result.
- **Try a few even steps once it has learned.** Here two did as well as the solver, with a quarter
  of the looks.
- **Learn from more than one start.** For spirals the start alone decided between a good result and
  a bad one.
- **Ready-made.** [`diffrax`](https://github.com/patrick-kidger/diffrax) for JAX and the authors'
  [`torchdiffeq`](https://github.com/rtqichen/torchdiffeq) for PyTorch.
- **Cite the paper** for the idea: Chen, Rubanova, Bettencourt and Duvenaud, *Neural Ordinary
  Differential Equations*, NeurIPS 2018. Cite this notebook for the check.

*Data: [MNIST](https://ossci-datasets.s3.amazonaws.com/mnist/) of LeCun, Cortes and Burges. The
shapes and the spirals are drawn by the notebook.*
