# @name Three ways, few digits and many
# @timeout 7200
JUDGED, LOOKS = 300, 5  # pictures of each kind to work out the likelihood of, and how often


def one_likelihood(count, way):
    """One way to learn from so many digits, and log p(x) of digits learned from and new ones."""
    some, key = learn_x[:count], jax.random.PRNGKey(0)

    def likely(weights, x):
        return float(log_likelihood(weights, jnp.asarray(x[:JUDGED]), key).mean())

    if way in WAYS:
        size = best_size(WAYS[way], some, 3, hidden=100)
        on_the_way = learn(WAYS[way], some, new_x, 3, MILLIONS, size, hidden=100, looks=LOOKS)[0]
    else:
        early = {size: next(by_monte_carlo_em(some, 0.1, size, looks=1)) for size in SIZES}
        size = max(SIZES, key=lambda s: likely(early[s], some))
        on_the_way = by_monte_carlo_em(some, MILLIONS, size, looks=LOOKS)
    return [
        {"digits": count, "way": way, "millions": MILLIONS * (n + 1) / LOOKS}
        | {"of": which, "log p(x)": likely(weights, x)}
        for n, weights in enumerate(on_the_way)
        for which, x in (("learned from", some), ("new", new_x))
    ]


likelihoods = [(count, way) for way in ("Monte Carlo EM", *WAYS) for count in (1000, 50000)]
likelihoods = side_by_side(one_likelihood, *zip(*likelihoods, strict=True))
marginal = pd.DataFrame([row for rows in likelihoods for row in rows])
marginal[marginal["millions"] == MILLIONS].pivot(
    index=["digits", "of"], columns="way", values="log p(x)"
).reset_index().round(1)
