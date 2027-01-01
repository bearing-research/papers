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
