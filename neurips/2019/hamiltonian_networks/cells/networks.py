# @name Three networks for the same slopes
WIDTH = 200
KINDS = ("direct", "Hamiltonian", "acceleration")


def turned(key, a, b):
    """A weight matrix that only turns and mirrors, which the authors start from."""
    return jax.random.orthogonal(key, max(a, b))[:a, :b]


def layer(key, a, b):
    """Shifts are drawn as PyTorch draws them, which is what the authors used."""
    first, second = jax.random.split(key)
    return turned(first, a, b), jax.random.uniform(second, (b,), minval=-1, maxval=1) / a**0.5


def fresh(key, ins, outs):
    keys = jax.random.split(key, 3)
    return {
        "in": layer(keys[0], ins, WIDTH),
        "mid": layer(keys[1], WIDTH, WIDTH),
        "out": turned(keys[2], WIDTH, outs),
        "per momentum": jnp.ones(()),
    }


def through(net, x):
    x = jnp.tanh(x @ net["in"][0] + net["in"][1])
    x = jnp.tanh(x @ net["mid"][0] + net["mid"][1])
    return x @ net["out"]


def outs_of(kind, size):
    return {"direct": size, "Hamiltonian": 1, "acceleration": size // 2}[kind]


def slopes_by(kind, net, state):
    """How fast each place and momentum changes. The first half of a state are places."""
    if kind == "direct":
        return through(net, state)
    half = state.shape[-1] // 2
    if kind == "acceleration":
        return jnp.concatenate([net["per momentum"] * state[..., half:], through(net, state)], -1)
    rise = jax.grad(lambda s: through(net, s).sum())(state)
    return jnp.concatenate([rise[..., half:], -rise[..., :half]], -1)


def off(kind, net, x, slopes):
    return ((slopes_by(kind, net, x) - slopes) ** 2).mean()


def learn(kind, key, x, slopes, steps, batch=None, decay=0.0, rate=1e-3):
    """Adam, on all the states at once or on a few drawn anew at each step."""
    start, draws = jax.random.split(key)
    net = fresh(start, x.shape[-1], outs_of(kind, x.shape[-1]))
    still = jax.tree.map(jnp.zeros_like, net)

    def one(state, t):
        net, mean, square = state
        some = slice(None)
        if batch:
            some = jax.random.randint(jax.random.fold_in(draws, t), (batch,), 0, len(x))
        loss, slope = jax.value_and_grad(lambda n: off(kind, n, x[some], slopes[some]))(net)
        slope = jax.tree.map(lambda g, w: g + decay * w, slope, net)
        mean = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, mean, slope)
        square = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g**2, square, slope)
        now = rate * jnp.sqrt(1 - 0.999 ** (t + 1)) / (1 - 0.9 ** (t + 1))
        net = jax.tree.map(lambda w, m, v: w - now * m / (jnp.sqrt(v) + 1e-8), net, mean, square)
        return (net, mean, square), loss

    (net, _, _), losses = jax.lax.scan(one, (net, still, still), jnp.arange(steps))
    return net, losses


def single(tree):
    return jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), tree)


def learn_all(kind, x, slopes, *settings):
    """The same network from several starts, each on data of its own."""
    keys = jax.random.split(jax.random.key(1), len(x))
    return jax.jit(jax.vmap(lambda key, a, b: learn(kind, key, a, b, *settings)))(
        keys, single(x), single(slopes)
    )
