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
