# @name Five networks, or one that drops numbers
# @timeout 7200
from functools import partial

RATES = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
DROPS = (0.005, 0.01, 0.05, 0.1)
NOISES = np.geomspace(0.003, 1, 40)  # the variance around an answer, for the dropout network


def loss(kind, drop, net, x, y, key):
    """What a network is taught by: the log score of what it says, or the squares of its misses."""
    middle, variance = spread(run(net, x, key, drop) if kind == "dropout" else run(net, x))
    return jnp.mean(surprise(middle, variance, y) if kind == "log score" else (y - middle) ** 2)


def splits(name, how_many, held=0.1, within=None):
    """Random splits, each on the scale of the rows to learn from. `within` splits those again, to
    choose settings without a look at the new rows."""
    x, y = TABLES[name]
    out = []
    for seed in range(how_many):
        order = np.random.default_rng(seed).permutation(len(x))
        known, new = np.split(order, [round((1 - held) * len(x))])
        if within:
            known, new = np.split(known, [round((1 - within) * len(known))])
        low, wide = x[known].mean(axis=0), x[known].std(axis=0)
        wide = np.where(wide > 0, wide, 1)
        mean, scale = y[known].mean(), y[known].std()
        one = [(x[known] - low) / wide, (y[known] - mean) / scale]
        out.append([*one, (x[new] - low) / wide, (y[new] - mean) / scale, scale])
    return [jnp.array(np.stack(part), jnp.float32) for part in zip(*out, strict=True)]


def learn(name, kind, x, y, rates, drops=(0.0,), nets=1, epochs=40):
    """Networks for each split, rate, share dropped and start, all learning side by side."""
    size = 100 if name == "protein" else 50
    steps = epochs * -(-x.shape[1] // 100)

    def one(x, y, rate, drop, key):
        net = start(key, (x.shape[1], size, 2))
        return adam(partial(loss, kind, drop), net, key, x, y, steps, 100, rate)

    many = one
    for axis in (
        (None,) * 4 + (0,),
        (None,) * 3 + (0, 0),
        (None, None, 0, None, 0),
        (0, 0) + (None,) * 2 + (0,),
    ):
        many = jax.vmap(many, axis)
    keys = jax.random.split(jax.random.key(0), (len(x), len(rates), len(drops), nets))
    return jax.jit(many)(x, y, jnp.array(rates), jnp.array(drops), keys)


def together(nets, kind, x):
    """What several networks say as one: the middle and the variance of the even mix of them."""
    middle, variance = spread(jax.vmap(run, (0, None))(nets, x))
    if kind == "squares":
        variance = jnp.full_like(middle, 1e-6)
    return middle.mean(axis=0), variance.mean(axis=0) + middle.var(axis=0)


def dropping(net, drop, x, y, passes=1000):
    """Many answers of one network, each with other numbers dropped. Gives their middle, and the
    surprise of y for each of the NOISES."""

    def add(sums, key):
        said = run(net, x, key, drop)[:, 0]
        far = -0.5 * (y - said) ** 2 / NOISES[:, None]
        return (sums[0] + said / passes, jnp.logaddexp(sums[1], far)), None

    keys = jax.random.split(jax.random.key(1), passes)
    (middle, total), _ = jax.lax.scan(add, (0 * y, jnp.full((len(NOISES), len(y)), -jnp.inf)), keys)
    noise = 0.5 * jnp.log(2 * jnp.pi * NOISES)
    return middle, (noise - (total.T - jnp.log(passes))).mean(axis=0)
