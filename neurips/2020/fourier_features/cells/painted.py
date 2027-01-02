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
