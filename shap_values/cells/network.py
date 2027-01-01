# @name Three networks that read digits
# @timeout 1800
from functools import partial

import jax
import jax.numpy as jnp

# Two layers that look at 4 by 4 pixels at a time and halve the picture, then two dense ones.
LAYERS = ((4, 4, 1, 32), (4, 4, 32, 64), (1600, 128), (128, 10))


def through(weights, x):
    """What a layer does to its input, before its shift and its bend."""
    if weights.ndim == 4:
        sides = ("NHWC", "HWIO", "NHWC")
        return jax.lax.conv_general_dilated(x, weights, (2, 2), "VALID", dimension_numbers=sides)
    return x.reshape(len(x), -1) @ weights


def steps_through(net, x):
    """What goes into each layer, and what each gives before its bend."""
    into, given = [x], []
    for weights, shift in net:
        given.append(through(weights, into[-1]) + shift)
        into.append(jax.nn.relu(given[-1]))
    return into[:-1], given


def scores(net, x):
    return steps_through(net, x)[1][-1]


@jax.jit
def one_step(net, mean, square, t, x, y):
    def loss(net):
        return -jax.nn.log_softmax(scores(net, x))[jnp.arange(len(y)), y].mean()

    slope = jax.grad(loss)(net)
    mean = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, mean, slope)
    square = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g**2, square, slope)
    size = 0.001 * jnp.sqrt(1 - 0.999**t) / (1 - 0.9**t)
    net = jax.tree.map(lambda w, m, v: w - size * m / (jnp.sqrt(v) + 1e-8), net, mean, square)
    return net, mean, square


def teach(seed=0, steps=3000, batch=128):
    """Learn to read digits with Adam."""
    keys = jax.random.split(jax.random.key(seed), len(LAYERS))
    net = [
        ((2 / np.prod(s[:-1])) ** 0.5 * jax.random.normal(k, s), jnp.zeros(s[-1]))
        for k, s in zip(keys, LAYERS, strict=True)
    ]
    mean = square = jax.tree.map(jnp.zeros_like, net)
    x, y = digits["learn"]
    draw = np.random.default_rng(seed)
    for t in range(1, steps + 1):
        some = draw.integers(0, len(y), batch)
        net, mean, square = one_step(net, mean, square, float(t), x[some], y[some])
    return net


networks = [teach(seed) for seed in range(3)]
x, y = digits["test"]
pd.DataFrame(
    [
        {
            "network": number,
            "new digits right, %": 100 * float((scores(net, x).argmax(axis=1) == y).mean()),
        }
        for number, net in enumerate(networks, 1)
    ]
).round(2)
