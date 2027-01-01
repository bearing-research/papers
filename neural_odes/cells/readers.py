# @name A network of six layers, and one that flows
WIDE = 32


def around(x, step):
    """Each place, or every second one, with its eight neighbours side by side: a convolution is
    then one multiplication."""
    x = jnp.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    tall = x.shape[1] - 2
    return jnp.concatenate(
        [x[:, a : a + tall : step, b : b + tall : step] for a in range(3) for b in range(3)],
        axis=-1,
    )


def leveled(x):
    """Level each picture by itself, in groups of eight filters."""
    some = x.reshape(*x.shape[:3], -1, 8)
    mean = some.mean((1, 2, 4), keepdims=True)
    some = (some - mean) / jnp.sqrt(some.var((1, 2, 4), keepdims=True) + 1e-5)
    return some.reshape(x.shape)


def block(x, time, weights):
    """What one block adds. The flow uses the same one all along, and tells it the time."""
    for one, shift, by_time in weights:
        x = around(jax.nn.relu(leveled(x)), 1) @ one + shift + by_time * time
    return x


def fresh_block(key):
    keys = jax.random.split(key, 2)
    wide = (2 / (9 * WIDE)) ** 0.5
    return [
        (size * wide * jax.random.normal(k, (9 * WIDE, WIDE)), jnp.zeros(WIDE), jnp.zeros(WIDE))
        for k, size in zip(keys, (1.0, 0.1), strict=True)
    ]


def fresh_reader(seed, blocks):
    """Two layers that halve the picture, then the blocks, then the ten answers."""
    keys = jax.random.split(jax.random.key(seed), 3 + blocks)
    first = (2 / 9) ** 0.5 * jax.random.normal(keys[0], (9, WIDE))
    second = (2 / (9 * WIDE)) ** 0.5 * jax.random.normal(keys[1], (9 * WIDE, WIDE))
    return {
        "first": (first, jnp.zeros(WIDE)),
        "second": (second, jnp.zeros(WIDE)),
        "blocks": [fresh_block(k) for k in keys[3:]],
        "last": (0.01 * jax.random.normal(keys[2], (WIDE, 10)), jnp.zeros(10)),
    }


def flowing(x, time, weights):
    return block(x, time, weights)


def halves(net, x):
    x = around(x, 2) @ net["first"][0] + net["first"][1]
    return around(jax.nn.relu(leveled(x)), 2) @ net["second"][0] + net["second"][1]


def read_off(net, x):
    return jax.nn.relu(leveled(x)).mean((1, 2)) @ net["last"][0] + net["last"][1]


def answers_for(net, x, how, tolerance=1e-3):
    """`how` is "residual", "one block six times", "flow", or "even steps" and their number."""
    x = halves(net, x)
    if how == "residual":
        for weights in net["blocks"]:
            x = x + block(x, 0.0, weights)
    elif how == "one block six times":
        for n in range(6):
            x = x + block(x, n / 6, net["blocks"][0]) / 6
    elif how == "flow":
        x = flow(flowing, x, 0.0, 1.0, tolerance, (net["blocks"][0],))
    else:
        x = even_steps(flowing, x, 0.0, 1.0, how[1], net["blocks"][0])
    return read_off(net, x)


@partial(jax.jit, static_argnames="how")
def one_step(state, t, x, y, how, size):
    def loss(net):
        return -jax.nn.log_softmax(answers_for(net, x, how, 1e-2))[jnp.arange(len(y)), y].mean()

    net, mean, square = state
    slope = jax.grad(loss)(net)
    mean = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, mean, slope)
    square = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g**2, square, slope)
    size = size * jnp.sqrt(1 - 0.999**t) / (1 - 0.9**t)
    net = jax.tree.map(lambda w, m, v: w - size * m / (jnp.sqrt(v) + 1e-8), net, mean, square)
    return net, mean, square


@partial(jax.jit, static_argnames="how")
def named(net, x, how, tolerance=1e-3):
    return answers_for(net, x, how, tolerance).argmax(axis=1)


def percent_wrong(net, how, tolerance=1e-3, count=10000):
    x, y = (part[:count] for part in digits["test"])
    said = [named(net, x[n : n + 500], how, tolerance) for n in range(0, count, 500)]
    return 100 * float((np.concatenate(said) != y).mean())


looks_for = jax.jit(
    lambda net, x, tolerance: solve(flowing, halves(net, x), 0.0, 1.0, tolerance, net["blocks"][0])[
        1
    ]
)


# How large the steps of learning are. Tried on digits held back from those to learn from: 0.002,
# 0.006 and 0.015 for six blocks, and up to 0.03 for one.
STRIDE = {"residual": 0.006, "one block six times": 0.015, "flow": 0.015}


def teach(how, seed, steps, batch=128):
    """Learn to read digits with Adam, its steps fading to nothing. Also gives how many looks the
    solver takes for the same 128 digits, twenty times along the way."""
    still = fresh_reader(seed, 6 if how == "residual" else 1)
    zero = jax.tree.map(jnp.zeros_like, still)
    state = (still, zero, zero)
    x, y = digits["learn"]
    draw = np.random.default_rng(seed)
    looks = []
    for t in range(1, steps + 1):
        some = draw.integers(0, len(y), batch)
        size = STRIDE[how] * (1 - (t - 1) / steps)
        state = one_step(state, float(t), x[some], y[some], how, size)
        if how == "flow" and t % (steps // 20) == 0:
            looks.append(int(looks_for(state[0], digits["test"][0][:128], 1e-3)))
    return state[0], looks


def weights_in(net):
    return sum(leaf.size for leaf in jax.tree.leaves(net))
