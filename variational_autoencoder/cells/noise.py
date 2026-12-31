# @name How noisy is each way to get the slope?
def usual_way(weights, x, key, compared=False):
    """The usual slope: draw, and push the encoder toward draws in proportion to how good they were.
    `compared` takes off how good the others in the batch were, a common way to calm it."""
    mean, spread = encode(weights, x)
    z = jax.lax.stop_gradient(mean + jnp.exp(spread / 2) * jax.random.normal(key, mean.shape))
    log_guess = log_normal(z, mean, spread)
    good = log_picture(weights, x, z) + log_normal(z) - log_guess
    if compared:
        good = good - (good.sum() - good) / (len(good) - 1)
    return -(jax.lax.stop_gradient(good) * log_guess).mean()


def usual_compared(weights, x, key):
    return usual_way(weights, x, key, compared=True)


def all_drawn(weights, x, key):
    """The paper's first version: the draw carries the slope, and the KL part is drawn too."""
    mean, spread = encode(weights, x)
    z = mean + jnp.exp(spread / 2) * jax.random.normal(key, mean.shape)
    good = log_picture(weights, x, z) + log_normal(z) - log_normal(z, mean, spread)
    return -good.mean()


SLOPES = {
    "the usual way": usual_way,
    "the usual way, compared": usual_compared,
    "all drawn": all_drawn,
    "KL by hand": by_bound,
}


@jax.jit
def variances(weights, x, key):
    """The variance of the encoder's slope over 200 draws for one batch, summed over weights."""
    out = {}
    for name, loss in SLOPES.items():

        def slope(k, loss=loss):
            each = jax.grad(loss)(weights, x, k)
            return jnp.concatenate(
                [part.ravel() for n in ("read", "mean", "spread") for part in each[n]]
            )

        keys = jax.random.split(key, 200)
        middle = jax.lax.map(slope, keys).mean(axis=0)
        off = jax.lax.map(lambda k, middle=middle: ((slope(k) - middle) ** 2).sum(), keys)
        out[name] = off.sum() / 199
    return out


noise = []
some = jnp.asarray(learn_x[:BATCH])
on_the_way, _ = learn(by_bound, learn_x, new_x, 20, 1, 0.01, looks=10)
start = first_weights(jax.random.PRNGKey(0), 20)
for seen, weights in (
    (0, start),
    (0.1, on_the_way[0]),
    (0.5, on_the_way[4]),
    (1, on_the_way[-1]),
):
    row = {way: float(v) for way, v in variances(weights, some, jax.random.PRNGKey(1)).items()}
    noise.append({"millions": seen} | row)
noise = pd.DataFrame(noise)
noise.round(1)
