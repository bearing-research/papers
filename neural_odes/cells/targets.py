# @name Three shapes to match
# @timeout 7200
from concurrent.futures import ThreadPoolExecutor


def wave(x):
    return jnp.sin(jnp.pi * x[..., 0] / 2)


def ends(x):
    """The two waves would go on for ever, so they fade out beyond 4 to either side."""
    return 0.5 * (jnp.maximum(jnp.abs(x[..., 0]) - 4, 0) / 0.4) ** 2


def log_of_two(a, b):
    return jnp.logaddexp(-0.5 * a**2, -0.5 * b**2)


SHAPES = {
    "ring": lambda x: (
        -0.5 * ((jnp.sqrt((x**2).sum(-1) + 1e-12) - 2) / 0.4) ** 2
        + log_of_two((x[..., 0] - 2) / 0.6, (x[..., 0] + 2) / 0.6)
    ),
    "wave": lambda x: -0.5 * ((x[..., 1] - wave(x)) / 0.4) ** 2 - ends(x),
    "forked wave": lambda x: (
        log_of_two(
            (x[..., 1] - wave(x)) / 0.35,
            (x[..., 1] - wave(x) + 3 * jnp.exp(-0.5 * ((x[..., 0] - 1) / 0.6) ** 2)) / 0.35,
        )
        - ends(x)
    ),
}
fine = jnp.linspace(-8, 8, 801)
GRID = jnp.stack(jnp.meshgrid(fine, fine, indexing="ij"), -1)
# So that a loss of 0 is a perfect match.
WHOLE = {
    name: float(jnp.log(jnp.exp(shape(GRID)).sum() * 0.02**2)) for name, shape in SHAPES.items()
}


def side_by_side(job, jobs):
    """Four at a time, one on each core."""
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(lambda one: job(*one), jobs))


def match(way, size, shape, seed):
    """Learn to turn the plain cloud into the shape, and give how far it still is from it (the
    Kullback-Leibler divergence), on 20,000 new points."""
    fresh, move = BENDERS[way]

    def loss(net, start):
        x, room = move(net, start)
        return (bell(start) - room - SHAPES[shape](x) + WHOLE[shape]).mean()

    def draw(key, count=256):
        return jax.random.normal(key, (count, 2))

    steps = {"continuous": 10000, "planar layers": 50000}[way]
    found = []
    for rate in (0.001, 0.005):
        net = taught(loss, fresh(jax.random.key(seed), size), steps, rate, draw, seed)
        found.append((float(loss(net, draw(jax.random.key(10**6), 20000))), rate, net))
    away, rate, net = best_of(found)
    points = move(net, draw(jax.random.key(7), 4000))[0]
    return {
        "way": way,
        "size": size,
        "shape": shape,
        "start": seed,
        "rate": rate,
        "off by": away,
        "points": np.asarray(points),
    }


matched = side_by_side(
    match,
    [
        (way, size, shape, seed)
        for way in BENDERS
        for shape in SHAPES
        for size in (2, 8, 32)
        for seed in range(2)
    ],
)
fits = pd.DataFrame([{k: v for k, v in one.items() if k != "points"} for one in matched])
fits.pivot_table(index=["shape", "size"], columns="way", values="off by", sort=False).round(
    3
).reset_index()
