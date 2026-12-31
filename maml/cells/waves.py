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
