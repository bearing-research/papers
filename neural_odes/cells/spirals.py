# @name A thousand spirals
ALONG = jnp.linspace(0, 6 * jnp.pi, 500)
GAP = float(ALONG[1])
SEEN = 100


def draw_spirals(key, count):
    """Spirals that turn one way or the other, as in the authors' code: 100 noisy points in a row,
    and the 200 true ones from the same start on, of which the last 100 are to be foretold. Also
    whether each of these 100 is at a place that some spiral is seen at."""
    a, b, c = jax.random.split(key, 3)
    out = 0.3 * ALONG
    there = jnp.stack([out * jnp.cos(ALONG) + 5, out * jnp.sin(ALONG)], 1)
    other = 6 * jnp.pi + 1 - ALONG
    back = jnp.stack([15 / other * jnp.cos(other) - 5, 15 / other * jnp.sin(other)], 1)
    begin = jax.random.randint(a, (count,), 100, 300)
    which = jax.random.bernoulli(b, 0.5, (count,))
    whole = jnp.where(which[:, None, None], there, back)
    places = begin[:, None] + jnp.arange(2 * SEEN)
    true = jnp.take_along_axis(whole, places[:, :, None], axis=1)
    met = places[:, SEEN:] < 300 + SEEN
    return true[:, :SEEN] + 0.3 * jax.random.normal(c, (count, SEEN, 2)), true, met


spirals = {
    "learn": draw_spirals(jax.random.key(1), 1000),
    "test": draw_spirals(jax.random.key(2), 1000),
}
pd.DataFrame([{"part": part, "spirals": len(seen)} for part, (seen, *_) in spirals.items()])
