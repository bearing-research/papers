# @name Networks that also say how sure they are

import jax
import jax.numpy as jnp


def start(key, sizes):
    """Weights of a small network, drawn as He and others do."""
    keys = jax.random.split(key, len(sizes) - 1)
    pairs = zip(keys, sizes[:-1], sizes[1:], strict=True)
    return [(jax.random.normal(k, (i, o)) * jnp.sqrt(2 / i), jnp.zeros(o)) for k, i, o in pairs]


def run(net, x, key=None, rate=0.0):
    """The network's answer. With a key, each number that goes into a layer is dropped at `rate`."""
    for n, (weights, bias) in enumerate(net):
        if key is not None:
            kept = jax.random.bernoulli(jax.random.fold_in(key, n), 1 - rate, x.shape)
            x = jnp.where(kept, x / (1 - rate), 0)
        x = x @ weights + bias
        if n < len(net) - 1:
            x = jax.nn.relu(x)
    return x


def spread(raw):
    """What a network says of a number: the middle, and the variance around it."""
    return raw[..., 0], jax.nn.softplus(raw[..., 1]) + 1e-6


def surprise(middle, variance, y):
    """Minus the log likelihood of y: low is good."""
    return 0.5 * (jnp.log(2 * jnp.pi * variance) + (y - middle) ** 2 / variance)


def adam(loss, net, key, x, y, steps, batch, rate):
    """Learn with Adam from batches drawn at random, all in one loop that JAX compiles."""
    still = jax.tree.map(jnp.zeros_like, net)

    def step(state, n):
        net, first, second = state
        drawn, more = jax.random.split(jax.random.fold_in(key, n))
        some = jax.random.randint(drawn, (batch,), 0, len(x))
        slope = jax.grad(loss)(net, x[some], y[some], more)
        first = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, first, slope)
        second = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g**2, second, slope)
        t = n + 1.0
        net = jax.tree.map(
            lambda w, m, v: w - rate * (m / (1 - 0.9**t)) / (jnp.sqrt(v / (1 - 0.999**t)) + 1e-8),
            net,
            first,
            second,
        )
        return (net, first, second), None

    return jax.lax.scan(step, (net, still, still), jnp.arange(steps))[0][0]
