# @name The older way: Monte Carlo EM
def move(weights, x, z, far, key):
    """Hybrid Monte Carlo: ten small steps toward likelier latent variables, and accepted or not."""
    push = jax.grad(lambda z: log_joint(weights, x, z).sum())
    one, two = jax.random.split(key)
    start = jax.random.normal(one, z.shape)
    now, speed = z, start + far / 2 * push(z)
    for n in range(10):
        now = now + far * speed
        speed = speed + far * (1 if n < 9 else 0.5) * push(now)
    gain = log_joint(weights, x, now) + log_normal(speed)
    gain -= log_joint(weights, x, z) + log_normal(start)
    yes = jnp.log(jax.random.uniform(two, gain.shape)) < gain
    return jnp.where(yes[:, None], now, z), yes.mean()


@partial(jax.jit, static_argnames="rounds")
def rounds_of_em(rounds, size, x, state, key):
    def one_round(state, key):
        weights, squares, chains, far = state
        which, moving = jax.random.split(key)
        at = jax.random.randint(which, (BATCH,), 0, len(x))
        z, accepted = move(weights, x[at], chains[at], far, moving)
        far = far * jnp.where(accepted > 0.9, 1.02, 0.98)  # the paper keeps 90% accepted
        for _ in range(5):
            slope = jax.grad(lambda w: -log_picture(w, x[at], z).mean())(weights)
            slope = jax.tree.map(lambda s, w: s + w / len(x), slope, weights)
            squares = jax.tree.map(lambda q, s: q + s**2, squares, slope)
            weights = jax.tree.map(
                lambda w, s, q: w - size * s / (jnp.sqrt(q) + 1e-8), weights, slope, squares
            )
        return (weights, squares, chains.at[at].set(z), far), None

    return jax.lax.scan(one_round, state, jax.random.split(key, rounds))[0]


def by_monte_carlo_em(x, millions, size, hidden=100, latent=3, looks=10, seed=0):
    """No encoder. Each digit keeps its own latent variables, and they move before every five steps
    of the decoder."""
    x, rounds = jnp.asarray(x), round(millions * 1e6 / (5 * BATCH) / looks)
    one, two, three = jax.random.split(jax.random.PRNGKey(seed), 3)
    weights = first_weights(one, latent, hidden)
    chains = jax.random.normal(two, (len(x), latent))
    state = weights, jax.tree.map(jnp.zeros_like, weights), chains, jnp.float32(0.05)
    for key in jax.random.split(three, looks):
        state = rounds_of_em(rounds, size, x, state, key)
        yield state[0]
