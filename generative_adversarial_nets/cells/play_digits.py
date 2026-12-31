# @name Play for digits
# @timeout 7200
def beginners(key):
    """Both players as the authors start them. The maker's first pictures are gray on average as
    real ones are."""

    def layers(key, sizes, widest):
        keys = jax.random.split(key, len(sizes))
        return [
            (jax.random.uniform(k, one, minval=-widest, maxval=widest), jnp.zeros(one[1]))
            for k, one in zip(keys, sizes, strict=True)
        ]

    first, second = jax.random.split(key)
    maker = layers(first, ((100, 1200), (1200, 1200), (1200, 784)), 0.05)
    gray = jnp.clip(jnp.array(learned).mean(axis=0), 1e-7, 1 - 1e-7)
    maker[-1] = maker[-1][0], jnp.log(gray / (1 - gray))
    return maker, layers(second, ((784, 1200), (240, 1200), (240, 1)), 0.005)


def play_digits(rules, seed):
    """Play one game. Gives 10,000 of the maker's digits after a tenth, a quarter and all of it,
    and the slopes."""
    first, second = jax.random.split(jax.random.key(seed))
    makers, _, slopes = play(rules, *beginners(first), jnp.array(learned), second)
    made = {}
    for look in (1, 4, 19):
        maker = jax.tree.map(lambda w, look=look: w[look], makers)
        some = make(rules, maker, jax.random.key(1000 + seed), 10000)
        made[(look + 1) * rules.rounds // 20] = np.asarray(some)
    return made, np.asarray(slopes).reshape(-1, 2)


OTHER = SHORT._replace(goal=GOALS[1])
digit_games = {
    "long game": play_digits(DIGITS, 0),
    "second start": play_digits(SHORT, 1),
    "third start": play_digits(SHORT, 2),
    "other goal": play_digits(OTHER, 0),
    "other goal, smaller steps": play_digits(OTHER._replace(rate=0.02), 0),
}
STARTED = ("long game", "second start", "third start")
