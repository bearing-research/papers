# @name A flow, or a recurrent network, for what comes next
# @timeout 7200
def fresh_latent(key):
    """The paper's sizes: a recurrent network of 25 that reads backward, a flow of 4 numbers with
    20 neurons, and 20 more to turn these into a point."""
    a, b, c, d = jax.random.split(key, 4)
    return {
        "read": dense(a, (3 + 25, 25)),
        "start": dense(b, (25, 8)),
        "flow": dense(c, (4, 20, 20, 4)),
        "show": dense(d, (4, 20, 2)),
    }


def pick_times(key, count, kept):
    """Which of the 100 times are seen, in order, for each spiral."""
    if kept == SEEN:
        return jnp.broadcast_to(jnp.arange(SEEN), (count, SEEN))
    return jnp.sort(jax.random.uniform(key, (count, SEEN)).argsort(axis=1)[:, :kept], axis=1)


def begins(net, seen, times):
    """Read what was seen from the last point to the first, each with the time since the one before
    or since the start, and give the middle and the log spread of where the flow may start."""
    gaps = GAP * jnp.diff(times, axis=1, prepend=0)
    points = jnp.take_along_axis(seen, times[:, :, None], axis=1)
    told = jnp.concatenate([points, gaps[:, :, None]], axis=2)[:, ::-1]

    def one(hidden, now):
        return jnp.tanh(through(net["read"], jnp.concatenate([now, hidden], 1))), None

    hidden = jax.lax.scan(one, jnp.zeros((len(seen), 25)), told.swapaxes(0, 1))[0]
    return jnp.split(through(net["start"], hidden), 2, axis=1)


def shown(net, start, count):
    """The points along the flow, one step of Runge and Kutta's method from each time to the
    next."""

    def one(state, _):
        ahead = even_steps(lambda s, t: through(net["flow"], s), state, 0.0, GAP, 1)
        return ahead, state

    return through(net["show"], jax.lax.scan(one, start, None, length=count)[1].swapaxes(0, 1))


def draw_batch(kept, batch=100):
    def draw(key):
        a, b, c = jax.random.split(key, 3)
        some = jax.random.randint(a, (batch,), 0, 1000)
        return spirals["learn"][0][some], pick_times(b, batch, kept), c

    return draw


def latent_loss(net, some):
    seen, times, key = some
    middle, spread = begins(net, seen, times)
    start = middle + jnp.exp(spread) * jax.random.normal(key, middle.shape)
    guess = jnp.take_along_axis(shown(net, start, SEEN), times[:, :, None], axis=1)
    points = jnp.take_along_axis(seen, times[:, :, None], axis=1)
    misfit = 0.5 * (((guess - points) / 0.3) ** 2).sum((1, 2))
    cost = 0.5 * (jnp.exp(2 * spread) + middle**2 - 1 - 2 * spread).sum(1)
    return (misfit + cost).mean() / times.shape[1]


def fresh_recurrent(key):
    a, b = jax.random.split(key)
    return {"read": dense(a, (3 + 25, 25)), "show": dense(b, (25, 4))}


def recurrent_step(net, hidden, point, gap):
    """Takes a point and the time to the next one, and gives the middle and log spread of that."""
    hidden = jnp.tanh(through(net["read"], jnp.concatenate([point, gap, hidden], 1)))
    return hidden, *jnp.split(through(net["show"], hidden), 2, axis=1)


def recurrent_loss(net, some):
    """Foretell each seen point from those before it."""
    seen, times, _ = some
    points = jnp.take_along_axis(seen, times[:, :, None], axis=1).swapaxes(0, 1)
    gaps = GAP * jnp.diff(times, axis=1).T[:, :, None]

    def one(hidden, now):
        point, gap, ahead = now
        hidden, middle, spread = recurrent_step(net, hidden, point, gap)
        return hidden, (0.5 * ((ahead - middle) / jnp.exp(spread)) ** 2 + spread).sum(1).mean()

    return jax.lax.scan(one, jnp.zeros((len(seen), 25)), (points[:-1], gaps, points[1:]))[1].mean()


def off_by(net, which, kept):
    """How far the 100 points after the last one seen are foretold wrong, on new spirals: all of
    them, and those at places that were met in learning."""
    seen, true, met = spirals["test"]
    times = pick_times(jax.random.key(5), len(seen), kept)
    if which == "latent ODE":
        guess = shown(net, begins(net, seen, times)[0], 2 * SEEN)[:, SEEN:]
    else:
        points = jnp.take_along_axis(seen, times[:, :, None], axis=1).swapaxes(0, 1)
        gaps = GAP * jnp.diff(times, axis=1, append=jnp.full((len(seen), 1), SEEN)).T[:, :, None]

        def read(hidden, now):
            hidden, middle, _ = recurrent_step(net, hidden, *now)
            return hidden, middle

        hidden, middles = jax.lax.scan(read, jnp.zeros((len(seen), 25)), (points, gaps))

        def go_on(now, _):
            hidden, point = now
            hidden, middle, _ = recurrent_step(net, hidden, point, jnp.full((len(seen), 1), GAP))
            return (hidden, middle), point

        guess = jax.lax.scan(go_on, (hidden, middles[-1]), None, length=SEEN)[1].swapaxes(0, 1)
    wrong = ((guess - true[:, SEEN:]) ** 2).mean(axis=2)
    return float(wrong.mean() ** 0.5), float(wrong[met].mean() ** 0.5), np.asarray(guess[:6])


FORESEERS = {
    "latent ODE": (fresh_latent, latent_loss),
    "recurrent network": (fresh_recurrent, recurrent_loss),
}


def foresee(which, kept, seed, steps=6000):
    fresh, loss = FORESEERS[which]
    net = taught(loss, fresh(jax.random.key(seed)), steps, 0.01, draw_batch(kept), seed)
    away, nearer_by, guess = off_by(net, which, kept)
    return {
        "which": which,
        "points seen": kept,
        "start": seed,
        "off by": away,
        "where met": nearer_by,
        "guess": guess,
    }


foreseen = side_by_side(
    foresee,
    [(which, kept, seed) for which in FORESEERS for kept in (30, 50, 100) for seed in range(3)],
)
foretold = pd.DataFrame([{k: v for k, v in one.items() if k != "guess"} for one in foreseen])
foretold.groupby(["points seen", "which"], sort=False)[["off by", "where met"]].mean().round(
    3
).reset_index()
