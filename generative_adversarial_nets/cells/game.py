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
