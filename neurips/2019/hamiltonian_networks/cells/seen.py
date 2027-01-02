# @name Learn from the pictures
# @timeout 7200
FILM_STEPS, TEST_FILMS = 10_000, 40


def folding(key, ins, outs):
    """Four layers with shortcuts, from a pair of pictures to two numbers or back."""
    sizes = [(ins, WIDTH), (WIDTH, WIDTH), (WIDTH, WIDTH), (WIDTH, outs)]
    keys = jax.random.split(key, 4)
    return [layer(k, a, b) for k, (a, b) in zip(keys, sizes, strict=True)]


def folded(layers, x):
    first, *middle, last = layers
    x = jax.nn.relu(x @ first[0] + first[1])
    for weights, shift in middle:
        x = x + jax.nn.relu(x @ weights + shift)
    return x @ last[0] + last[1]


def film_loss(kind, net, now, later):
    """The pictures have to come back, the two numbers have to move as foretold, and the second has
    to be how much the first changes."""
    small, small_later = folded(net["fold"], now), folded(net["fold"], later)
    back = ((folded(net["unfold"], small) - now) ** 2).mean()
    moved = ((small + slopes_by(kind, net["slopes"], small) - small_later) ** 2).mean()
    change = ((small[:, 1] - (small_later[:, 0] - small[:, 0])) ** 2).mean()
    return back + change + 0.1 * moved


def learn_film(kind, key, now, later):
    keys = jax.random.split(key, 4)
    net = {
        "fold": folding(keys[0], now.shape[-1], 2),
        "unfold": folding(keys[1], 2, now.shape[-1]),
        "slopes": fresh(keys[2], 2, outs_of(kind, 2)),
    }
    still = jax.tree.map(jnp.zeros_like, net)

    def one(state, t):
        net, mean, square = state
        some = jax.random.randint(jax.random.fold_in(keys[3], t), (200,), 0, len(now))
        slope = jax.grad(lambda n: film_loss(kind, n, now[some], later[some]))(net)
        slope = jax.tree.map(lambda g, w: g + 1e-5 * w, slope, net)
        mean = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, mean, slope)
        square = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g**2, square, slope)
        now_ = 1e-3 * jnp.sqrt(1 - 0.999 ** (t + 1)) / (1 - 0.9 ** (t + 1))
        net = jax.tree.map(lambda w, m, v: w - now_ * m / (jnp.sqrt(v) + 1e-8), net, mean, square)
        return (net, mean, square), None

    (net, _, _), _ = jax.lax.scan(one, (net, still, still), jnp.arange(FILM_STEPS))
    return net


film_rows, film_paths = [], {}
for start, film in enumerate(films):
    flat = {name: x[TEST_FILMS:].reshape(-1, x.shape[-1]) for name, x in film.items()}
    for kind in ("direct", "Hamiltonian"):
        go = jax.jit(lambda key, a, b: learn_film(kind, key, a, b))
        net = go(jax.random.key(start), flat["now"], flat["next"])
        small = np.asarray(folded(net["fold"], flat["now"]))
        read, *_ = np.linalg.lstsq(np.c_[small, np.ones(len(small))], flat["state"], rcond=None)
        begin = np.asarray(folded(net["fold"], film["now"][:TEST_FILMS, 0]))
        path = run_all(kind, jax.tree.map(lambda x: x[None], net["slopes"]), begin, 99.0, 990, 100)[
            0
        ]
        state = path @ read[:2] + read[2]
        truth = film["state"][:TEST_FILMS]
        film_paths[kind, start] = state
        tests = [film[name][:TEST_FILMS].reshape(-1, 2 * SIDE**2) for name in ("now", "next")]
        film_rows.append(
            {
                "network": kind,
                "start": start,
                "test loss": float(film_loss(kind, net, *tests)),
                "energy off by": ((energy_in_film(state) - energy_in_film(truth)) ** 2).mean(),
                "angle off by, at the end": ((state - truth)[:, -1, 0] ** 2).mean(),
                "angle off by, on average": ((state - truth)[..., 0] ** 2).mean(),
                "read off by": (
                    (np.c_[small, np.ones(len(small))] @ read - flat["state"]) ** 2
                ).mean(),
            }
        )
film_table = pd.DataFrame(film_rows)
film_table.groupby("network", sort=False).mean().drop(columns="start").reset_index()
