# @name Points whose spread is known
def hills(key, count):
    """One number each: a low wide hill and a high narrow one."""
    which, noise = jax.random.split(key)
    left = jax.random.bernoulli(which, 0.6, (count,))
    z = jax.random.normal(noise, (count,))
    return jnp.where(left, -2 + z, 2 + 0.5 * z)[:, None]


def moons(key, count):
    """Two numbers each: two half circles that reach into each other, with some noise."""
    which, where, noise = jax.random.split(key, 3)
    up = jax.random.bernoulli(which, 0.5, (count,))
    turn = jnp.pi * jax.random.uniform(where, (count,))
    x = jnp.where(up, jnp.cos(turn), 1 - jnp.cos(turn))
    y = jnp.where(up, jnp.sin(turn), 0.5 - jnp.sin(turn))
    return jnp.stack([x, y], axis=1) + 0.1 * jax.random.normal(noise, (count, 2))


def apart(one, other):
    """The energy distance between two sets of points: zero only for the same spread."""

    def mean(a, b):
        return jnp.sqrt(((a[:, None] - b[None]) ** 2).sum(axis=-1) + 1e-12).mean()

    return 2 * mean(one, other) - mean(one, one) - mean(other, other)


def small_layers(key, sizes):
    """The weights of a network before it has learned, drawn as He and others do."""
    keys = jax.random.split(key, len(sizes) - 1)
    pairs = zip(keys, sizes[:-1], sizes[1:], strict=True)
    return [(jax.random.normal(k, (i, o)) * jnp.sqrt(2 / i), jnp.zeros(o)) for k, i, o in pairs]


def points_game(rules, shape, width, key):
    """One game from its own start: two layers of 128 for each player."""
    one, other, points, rest = jax.random.split(key, 4)
    players = (
        small_layers(one, (rules.noise, 128, 128, width)),
        small_layers(other, (width, 128, 128, 1)),
    )
    return play(rules, *players, shape(points, 50000), rest)


SHAPES = {"hills": hills, "moons": moons}
STARTS = 5
small_games = {
    name: jax.vmap(partial(points_game, POINTS, shape, width))(
        jax.random.split(jax.random.key(1), STARTS)
    )
    for (name, shape), width in zip(SHAPES.items(), (1, 2), strict=True)
}
