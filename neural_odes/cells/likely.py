# @name Two circles and two moons
# @timeout 7200
def circles(key, count=512):
    """Two rings, as scikit-learn draws them, twice as large."""
    a, b, c = jax.random.split(key, 3)
    turn = 2 * jnp.pi * jax.random.uniform(a, (count,))
    far = jnp.where(jax.random.bernoulli(b, 0.5, (count,)), 1.0, 0.5)
    ring = far[:, None] * jnp.stack([jnp.cos(turn), jnp.sin(turn)], 1)
    return 2 * (ring + 0.06 * jax.random.normal(c, (count, 2)))


def moons(key, count=512):
    a, b, c = jax.random.split(key, 3)
    turn = jnp.pi * jax.random.uniform(a, (count,))
    upper = jnp.stack([jnp.cos(turn), jnp.sin(turn)], 1)
    lower = jnp.stack([1 - jnp.cos(turn), 0.5 - jnp.sin(turn)], 1)
    both = jnp.where(jax.random.bernoulli(b, 0.5, (count,))[:, None], upper, lower)
    return 2 * (both + 0.06 * jax.random.normal(c, (count, 2)) - jnp.array([0.5, 0.25]))


POINTS = {"two circles": circles, "two moons": moons}


def unlikely(way):
    """The negative log of how likely points are, when they are moved back to the plain cloud. The
    planar layers are taught in this direction, as they cannot be undone by a formula."""

    def loss(net, x):
        if way == "continuous":
            start, room = flowed(net, x, True)
        else:
            start, room = planar(net, x)
        return -(bell(start) + room).mean()

    return loss


def by_likelihood(way, name, seed):
    fresh, _ = BENDERS[way]
    loss, draw = unlikely(way), POINTS[name]
    steps = {"continuous": 10000, "planar layers": 50000}[way]
    found = []
    for rate in {"continuous": (0.001, 0.003), "planar layers": (0.001, 0.005)}[way]:
        net = taught(loss, fresh(jax.random.key(seed), 64), steps, rate, draw, seed)
        found.append((float(loss(net, draw(jax.random.key(10**6), 20000))), rate, net))
    return {"way": way, "points": name, "start": seed} | dict(
        zip(("unlikely", "rate", "net"), best_of(found), strict=True)
    )


likely = side_by_side(
    by_likelihood, [(way, name, seed) for way in BENDERS for name in POINTS for seed in range(2)]
)
likely_table = pd.DataFrame([{k: v for k, v in one.items() if k != "net"} for one in likely])
likely_table.pivot_table(index="points", columns="way", values="unlikely").round(3).reset_index()
