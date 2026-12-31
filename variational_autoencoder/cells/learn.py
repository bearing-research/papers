# @name Learn, and look at the bound on the way
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from queue import SimpleQueue


@partial(jax.jit, static_argnames=("loss", "steps", "watch"))
def stretch(loss, steps, watch, size, x, new, state, key):
    """Some steps of Adagrad on batches of 100, as in the paper, and then a look at the bound on
    pictures learned from and on new ones."""

    def step(state, key):
        weights, squares = state
        which, noise = jax.random.split(key)
        some = x[jax.random.randint(which, (BATCH,), 0, len(x))]
        slope = jax.grad(loss)(weights, some, noise)
        # The paper's weak pull of every weight to zero, a standard normal prior.
        slope = jax.tree.map(lambda s, w: s + w / len(x), slope, weights)
        squares = jax.tree.map(lambda q, s: q + s**2, squares, slope)
        move = jax.tree.map(lambda s, q: size * s / (jnp.sqrt(q) + 1e-8), slope, squares)
        return (jax.tree.map(jnp.subtract, weights, move), squares), None

    on, look = jax.random.split(key)
    state, _ = jax.lax.scan(step, state, jax.random.split(on, steps))
    return state, [bound(state[0], some[:watch], look, 5).mean() for some in (x, new)]


def learn(loss, x, new, latent, millions, size, hidden=500, looks=20, seed=0, watch=5000):
    """Learn from `x`, and watch `new`. Gives the weights at each of `looks` looks on the way, and
    the bound on both."""
    x, new = jnp.asarray(x), jnp.asarray(new)
    steps = round(millions * 1e6 / BATCH / looks)
    one, two = jax.random.split(jax.random.PRNGKey(seed))
    weights = first_weights(one, latent, hidden, x.shape[1])
    state, on_the_way, path = (weights, jax.tree.map(jnp.zeros_like, weights)), [], []
    for n, key in enumerate(jax.random.split(two, looks)):
        state, (known, unknown) = stretch(loss, steps, watch, size, x, new, state, key)
        on_the_way.append(jax.tree.map(np.asarray, state[0]))
        seen = {"learned from": float(known), "new": float(unknown)}
        path.append({"millions": millions * (n + 1) / looks} | seen)
    return on_the_way, pd.DataFrame(path)


def side_by_side(job, *lists):
    """Run a job for each item, one on each of the four devices that `notebook.toml` asks JAX for.
    Networks this small gain little from sharing one job among all processors."""
    free = SimpleQueue()
    for device in jax.devices():
        free.put(device)

    def run(*items):
        device = free.get()
        try:
            with jax.default_device(device):
                return job(*items)
        finally:
            free.put(device)

    with ThreadPoolExecutor(len(jax.devices())) as pool:
        return list(pool.map(run, *lists))
