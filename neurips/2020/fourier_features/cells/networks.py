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
