# @name A network, with and without normalization
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np


def start(seed, shapes, size, normed):
    """First weights drawn from a bell curve. `size` is how wide it is, or "fitted", as wide as
    Glorot and Bengio (2010) fit it to each layer. A normalized layer also has a stretch."""
    keys = jax.random.split(jax.random.key(seed), len(shapes))
    net = []
    for depth, (key, shape) in enumerate(zip(keys, shapes, strict=True)):
        *reach, coming, going = shape
        wide = (2 / (np.prod(reach) * (coming + going))) ** 0.5 if size == "fitted" else size
        layer = {"weights": wide * jax.random.normal(key, shape), "shift": jnp.zeros(going)}
        if normed and depth < len(shapes) - 1:
            layer["stretch"] = jnp.ones(going)
        net.append(layer)
    return net


def normalize(x, known=None):
    """The paper's idea: give every unit's input mean 0 and variance 1, over this batch, or with
    the mean and variance that are already known. In photos, over all places too."""
    places = tuple(range(x.ndim - 1))
    mean, variance = (x.mean(places), x.var(places)) if known is None else known
    return (x - mean) / jnp.sqrt(variance + 1e-5), (mean, variance)


def disturb(x, key):
    """Santurkar and others' noise: another shift and stretch for each unit in each step, and a
    little more for each picture."""
    keys = jax.random.split(key, 4)
    shift = jax.random.uniform(keys[0], x.shape[-1:], minval=-0.5, maxval=0.5)
    stretch = jax.random.uniform(keys[1], x.shape[-1:], minval=1, maxval=1.25)
    shift += jax.random.uniform(keys[2], x.shape, minval=-0.1, maxval=0.1)
    return (stretch + 0.1 * jax.random.normal(keys[3], x.shape)) * x + shift


def run(net, x, bend, known=None, key=None, noisy=False, drop=0.0):
    """The scores of the ten answers, with what each layer's bends were given, and the means and
    variances used. A layer whose weights have four sides looks at photos, 3 by 3 pixels at a
    time, and where it gets wider it halves the picture."""
    given, used = [], []
    for depth, layer in enumerate(net[:-1]):
        weights = layer["weights"]
        if weights.ndim == 4:
            step = 1 if weights.shape[2] == weights.shape[3] else 2
            sides = ("NHWC", "HWIO", "NHWC")
            x = jax.lax.conv_general_dilated(
                x, weights, (step, step), "SAME", dimension_numbers=sides
            )
        else:
            x = x @ weights
        if "stretch" in layer:
            x, seen = normalize(x, known and known[depth])
            used.append(seen)
            if noisy:
                x = disturb(x, jax.random.fold_in(key, depth))
            x = layer["stretch"] * x
        x = x + layer["shift"]
        given.append(x)
        x = bend(x)
        if key is not None and not noisy:
            kept = jax.random.bernoulli(jax.random.fold_in(key, depth), 1 - drop, x.shape)
            x = jnp.where(kept, x / (1 - drop), 0)
    if x.ndim == 4:
        x = x.mean((1, 2))
    return x @ net[-1]["weights"] + net[-1]["shift"], given, used


@partial(jax.jit, static_argnames=("bend", "noisy", "push"))
def one_step(net, moving, rate, key, x, y, bend, noisy, drop, push):
    def loss(net):
        scores = run(net, x, bend, key=key, noisy=noisy, drop=drop)[0]
        return -jax.nn.log_softmax(scores)[jnp.arange(len(y)), y].mean()

    slope = jax.grad(loss)(net)
    moving = jax.tree.map(lambda m, g: push * m + g, moving, slope)
    return jax.tree.map(lambda w, m: w - rate * m, net, moving), moving


def learn(
    net,
    seed,
    parts,
    steps,
    rate,
    bend=jax.nn.sigmoid,
    *,
    batch=60,
    looks=100,
    noisy=False,
    drop=0.0,
    push=0.0,
    fade=1.0,
):
    """Learn by plain steps down the slope, and hand out the network at each look. `push` keeps
    some of the last move, and `fade` is the share of the rate that is left at the end."""
    x, y = parts["learn"]
    draw = np.random.default_rng(seed)
    key = jax.random.key(seed) if noisy or drop else None
    moving = jax.tree.map(jnp.zeros_like, net)
    for step in range(1, steps + 1):
        chosen = draw.integers(0, len(y), batch)
        some = x[chosen]
        if some.ndim == 4:  # Photos are mirrored half of the time.
            some[: batch // 2] = some[: batch // 2, :, ::-1]
        now = rate * fade ** (step / steps)
        fresh = None if key is None else jax.random.fold_in(key, step)
        net, moving = one_step(net, moving, now, fresh, some, y[chosen], bend, noisy, drop, push)
        if step % (steps // looks) == 0:
            yield step, net


def percent_right(net, parts, part, bend=jax.nn.sigmoid):
    """Right answers in a hundred. A normalized network then uses the means and variances of
    2,000 pictures it learned from, so that an answer does not depend on the other pictures."""
    x, y = parts[part]
    known = run(net, parts["learn"][0][:2000], bend)[2]
    halves = [judge(net, x[n : n + 2500], bend, known) for n in range(0, len(y), 2500)]
    return 100 * float((np.concatenate(halves) == y).mean())


@partial(jax.jit, static_argnames="bend")
def judge(net, x, bend, known):
    return run(net, x, bend, known or None)[0].argmax(axis=1)
