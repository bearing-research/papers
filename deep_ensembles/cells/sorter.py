# @name Networks that sort pictures
from functools import partial

WIDE = (784, 200, 200, 200, 10)


def begin(key, sizes=WIDE):
    """Three layers of 200, each with its own scale and shift after the batch is made even."""
    return [(w, b, jnp.ones(len(b))) for w, b in start(key, sizes)]


def sort(net, x, even=None, key=None, drop=0.0):
    """Scores for the ten classes, and each layer's average and spread over the batch. `even` has
    those of the rows it learned from, to use in place of the batch's own."""
    seen = []
    for n, (weights, shift, scale) in enumerate(net):
        x = x @ weights
        if n < len(net) - 1:
            seen.append((x.mean(axis=0), x.var(axis=0)))
            middle, spreads = seen[-1] if even is None else even[n]
            x = jax.nn.relu(scale * (x - middle) / jnp.sqrt(spreads + 1e-5) + shift)
            if key is not None:
                kept = jax.random.bernoulli(jax.random.fold_in(key, n), 1 - drop, x.shape)
                x = jnp.where(kept, x / (1 - drop), 0)
        else:
            x = x + shift
    return x, seen


def sorting_loss(way, drop, net, x, y, key):
    """The log score. `pushed` adds each picture again after a small step in the direction that
    hurts most, and `noise` after one in a random direction."""

    def score(net, x):
        said = jax.nn.log_softmax(sort(net, x, key=key if drop else None, drop=drop)[0])
        return -said[jnp.arange(len(y)), y].mean()

    if way == "plain":
        return score(net, x)
    if way == "pushed":
        away = jnp.sign(jax.grad(score, 1)(net, x))
    else:
        away = jax.random.rademacher(jax.random.fold_in(key, 9), x.shape, x.dtype)
    return score(net, x) + score(net, x + PUSH * away)


PUSH = 0.01  # a hundredth of the range from black to white, as in the paper


@partial(jax.jit, static_argnames=("way", "drop", "epochs", "nets", "sizes"))
def teach(x, y, key, way="plain", drop=0.0, epochs=10, nets=5, sizes=WIDE):
    """Several networks side by side, each from its own start and its own order of pictures."""

    def one(key):
        net = begin(key, sizes)
        steps = epochs * (len(x) // 100)
        net = adam(partial(sorting_loss, way, drop), net, key, x, y, steps, 100, 0.001)
        # The averages and spreads of 10,000 pictures, for use on one new picture at a time. With
        # numbers left out if that is how it learned and answers, since they widen the spreads.
        return net, sort(net, x[:10000], key=key if drop else None, drop=drop)[1]

    return jax.vmap(one)(jax.random.split(key, nets))


@jax.jit
def chances(taught, x):
    """What each network says of each picture."""
    return jax.vmap(lambda one: jax.nn.softmax(sort(one[0], x, one[1])[0]))(taught)
