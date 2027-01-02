# @name Which digits does it make?
@jax.jit
def teach_sorter(x, y, key):
    """An ordinary network that tells the ten digits apart."""

    def wrong(net, x, y):
        said = jax.nn.log_softmax(through(net, x))
        return -said[jnp.arange(len(y)), y].mean()

    def step(state, key):
        some = jax.random.randint(key, (100,), 0, len(x))
        return adam(state, jax.grad(wrong)(state[0], x[some], y[some]), 0.001), None

    begin, learn = jax.random.split(key)
    keys = jax.random.split(learn, 6000)
    return jax.lax.scan(step, ready(small_layers(begin, (784, 256, 10))), keys)[0][0]


sorter = teach_sorter(jnp.array(learned), jnp.array(kinds[:50000]), jax.random.key(0))


def sorted_as(some):
    return np.asarray(through(sorter, some).argmax(axis=1))


def shares(some):
    """How many of every hundred are each of the ten digits."""
    return 100 * np.bincount(sorted_as(some), minlength=10) / len(some)


print(f"The sorter tells {100 * (sorted_as(new_pictures) == new_kinds).mean():.1f}% of new ones.")
which = pd.DataFrame(
    {"real": shares(new_pictures)}
    | {game: shares(list(digit_games[game][0].values())[-1]) for game in STARTED}
)
which.rename_axis("digit").reset_index().round(1)
