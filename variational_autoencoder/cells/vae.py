# @name The model, and two ways to learn it
import jax
import jax.numpy as jnp

BATCH = 100


def first_weights(key, latent, hidden=500, pixels=784):
    """An encoder from pixels to a mean and a spread for each latent variable, and a decoder back.
    The paper draws every weight from a normal distribution with variance 0.01."""
    shapes = {
        "read": (pixels, hidden),
        "mean": (hidden, latent),
        "spread": (hidden, latent),
        "draw": (latent, hidden),
        "pixel": (hidden, pixels),
    }
    keys = jax.random.split(key, len(shapes))
    return {
        name: (0.1 * jax.random.normal(k, shape), jnp.zeros(shape[1]))
        for k, (name, shape) in zip(keys, shapes.items(), strict=True)
    }


def layer(weights, name, x):
    times, plus = weights[name]
    return x @ times + plus


def encode(weights, x):
    """The mean and the log variance of the latent variables, given a picture."""
    seen = jnp.tanh(layer(weights, "read", x))
    return layer(weights, "mean", seen), layer(weights, "spread", seen)


def log_picture(weights, x, z):
    """log p(x | z): how likely the decoder finds this picture."""
    score = layer(weights, "pixel", jnp.tanh(layer(weights, "draw", z)))
    return (x * score - jax.nn.softplus(score)).sum(axis=-1)


def log_normal(z, mean=0.0, spread=0.0):
    """The log density of a normal distribution. `spread` is the log of its variance."""
    each = jnp.log(2 * jnp.pi) + spread + (z - mean) ** 2 * jnp.exp(-spread)
    return -0.5 * each.sum(axis=-1)


def distance(mean, spread):
    """The KL divergence between the encoder's guess and a standard normal, worked out by hand."""
    return 0.5 * (jnp.exp(spread) + mean**2 - 1 - spread).sum(axis=-1)


def bound(weights, x, key, draws=1):
    """The paper's lower bound on log p(x). The latent variables are drawn as mean + noise times
    spread, so that the slope can pass through the draw."""
    mean, spread = encode(weights, x)
    noise = jax.random.normal(key, (draws, *mean.shape))
    return log_picture(weights, x, mean + jnp.exp(spread / 2) * noise).mean(axis=0) - distance(
        mean, spread
    )


def by_bound(weights, x, key):
    """What the paper's method goes down on."""
    return -bound(weights, x, key).mean()


def by_wake_and_sleep(weights, x, key):
    """Wake: guess the latent variables of a real picture, and teach the decoder to draw it.
    Sleep: let the decoder dream up a picture, and teach the encoder what it was dreamt from."""
    one, two, three = jax.random.split(key, 3)
    mean, spread = encode(weights, x)
    z = jax.lax.stop_gradient(mean + jnp.exp(spread / 2) * jax.random.normal(one, mean.shape))
    wake = log_picture(weights, x, z)
    dream = jax.random.normal(two, mean.shape)
    chance = jax.nn.sigmoid(layer(weights, "pixel", jnp.tanh(layer(weights, "draw", dream))))
    picture = jax.lax.stop_gradient(jax.random.bernoulli(three, chance).astype(x.dtype))
    sleep = log_normal(dream, *encode(weights, picture))
    return -(wake + sleep).mean()
