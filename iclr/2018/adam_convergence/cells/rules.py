# @name Adam and AMSGrad, for networks
from functools import partial

import jax
import jax.numpy as jnp


def start(seed, shapes):
    """First weights drawn as He and others do. The last layer starts at 0."""
    keys = jax.random.split(jax.random.key(seed), len(shapes))
    net = []
    for depth, (key, shape) in enumerate(zip(keys, shapes, strict=True)):
        wide = (2 / np.prod(shape[:-1])) ** 0.5 if depth < len(shapes) - 1 else 0.0
        net.append((wide * jax.random.normal(key, shape), jnp.zeros(shape[-1])))
    return net


def patches(x):
    """Every second place with its eight neighbours, side by side: a convolution that halves the
    picture is then one multiplication."""
    x = jnp.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    size = (x.shape[1] - 1) // 2
    return jnp.concatenate(
        [x[:, a : a + 2 * size : 2, b : b + 2 * size : 2] for a in range(3) for b in range(3)],
        axis=-1,
    )


def run(net, x):
    """The scores of the ten answers. While a layer's weights fit nine neighbours, it looks at
    the photo in patches, and after that at all of it at once."""
    for depth, (weights, shift) in enumerate(net):
        if x.ndim == 4 and len(weights) == 9 * x.shape[-1]:
            x = patches(x)
        else:
            x = x.reshape(len(x), -1)
        x = x @ weights + shift
        if depth < len(net) - 1:
            x = jax.nn.relu(x)
    return x


def loss(net, x, y):
    return -jax.nn.log_softmax(run(net, x))[jnp.arange(len(y)), y].mean()


@partial(jax.jit, static_argnames="keep_largest")
def one_step(state, x, y, size, memory, keep_largest):
    """Both divide the average slope by the root of the average squared slope. AMSGrad divides by
    the largest that this average has ever been."""
    net, mean, square, largest = state
    slope = jax.grad(loss)(net, x, y)
    mean = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, mean, slope)
    square = jax.tree.map(lambda v, g: memory * v + (1 - memory) * g**2, square, slope)
    largest = jax.tree.map(jnp.maximum, largest, square)
    by = largest if keep_largest else square
    net = jax.tree.map(lambda w, m, v: w - size * m / (jnp.sqrt(v) + 1e-8), net, mean, by)
    return net, mean, square, largest


average_loss = jax.jit(loss)


def cost(net, x, y):
    """The average loss on these pictures, 2,500 at a time, each done before the next begins."""
    some = range(0, len(y), 2500)
    return np.mean([float(average_loss(net, x[n : n + 2500], y[n : n + 2500])) for n in some])


def learn(name, memory, size, seed, shapes, parts, steps, shrink, looks=1):
    """Learn from 128 pictures at a time, with steps that shrink as one over the root of their
    number or not. Gives the losses on the pictures learned from and on new ones at each look."""
    x, y = parts["learn"]
    draw = np.random.default_rng(seed)
    net = start(seed, shapes)
    state = (net, *(jax.tree.map(jnp.zeros_like, net) for _ in range(3)))
    seen = []
    for step in range(1, steps + 1):
        some = draw.integers(0, len(y), 128)
        now = size / step**0.5 if shrink else size
        state = one_step(state, x[some], y[some], now, memory, name == "AMSGrad")
        if step % (steps // looks) == 0:
            seen.append((cost(state[0], *parts["learn"]), cost(state[0], *parts["test"])))
    return np.array(seen)
