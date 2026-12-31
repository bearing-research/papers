# @name Is the judge near its best on the way?
def hills_density(x):
    """How thick the real points are at x."""
    left = 0.6 * jnp.exp(-((x + 2) ** 2) / 2)
    right = 0.4 * jnp.exp(-(((x - 2) / 0.5) ** 2) / 2) / 0.5
    return (left + right) / jnp.sqrt(2 * jnp.pi)


def near_best(maker, net, bins=100):
    """The judge against the best one, p / (p + q), in 100 bins, each counted by its points."""
    edges = jnp.linspace(-7, 5, bins + 1)
    middle = (edges[1:] + edges[:-1]) / 2
    p = hills_density(middle) * (edges[1] - edges[0])
    made = make(POINTS, maker, jax.random.key(3), 400000)[:, 0]
    q = jnp.histogram(made, edges)[0] / len(made)
    best = p / jnp.maximum(p + q, 1e-12)
    says = jax.nn.sigmoid(judge(POINTS, net, middle[:, None]))
    weight = p + q
    centered = [v - (weight * v).sum() / weight.sum() for v in (best, says)]
    spread = [jnp.sqrt((weight * v**2).sum() / weight.sum()) for v in centered]
    together = (weight * centered[0] * centered[1]).sum() / weight.sum()
    off = (weight * jnp.abs(best - says)).sum() / weight.sum()
    return together / spread[0] / spread[1], spread[0], off


rounds = POINTS.rounds // 20 * np.arange(1, 21)
closeness = jax.lax.map(
    lambda one: jax.lax.map(lambda look: near_best(*look), one), small_games["hills"][:2]
)
nearness = pd.DataFrame(
    {
        "rounds": rounds,
        "correlation": np.median(closeness[0], axis=0),
        "how much the best one varies": np.median(closeness[1], axis=0),
        "how far off": np.median(closeness[2], axis=0),
    }
)
nearness.round(3)
