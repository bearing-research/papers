# @name How likely is a digit, all latent variables considered?
GRID = 25


def log_joint(weights, x, z):
    return log_picture(weights, x, z) + log_normal(z)


@jax.jit
def log_likelihood(weights, x, key):
    """log p(x) for a model with three latent variables, the same way however it was learned.
    A grid says where the latent variables of a picture can be, and two rounds of draws from a
    normal distribution around there narrow it down. A last round weighs its draws."""
    side = jnp.linspace(-4, 4, GRID)
    grid = jnp.stack(jnp.meshgrid(side, side, side, indexing="ij"), axis=-1).reshape(-1, 3)
    score = layer(weights, "pixel", jnp.tanh(layer(weights, "draw", grid)))
    on_grid = x @ score.T - jax.nn.softplus(score).sum(axis=1) + log_normal(grid)

    def around(z, log_weight, least):
        share = jax.nn.softmax(log_weight)
        middle = share @ z
        off = z - middle
        return middle, (off * share[:, None]).T @ off + least * jnp.eye(3)

    def draws(picture, middle, wide, key, count):
        root = jnp.linalg.cholesky(wide)
        noise = jax.random.normal(key, (count, 3))
        z = middle + noise @ root.T
        log_drawn = log_normal(noise) - jnp.log(jnp.diag(root)).sum()
        return z, log_joint(weights, picture, z) - log_drawn

    def one(picture, on_grid, key):
        middle, wide = around(grid, on_grid, (side[1] - side[0]) ** 2 / 4)
        for k in jax.random.split(key, 2):
            middle, wide = around(*draws(picture, middle, 1.5 * wide, k, 300), 1e-5)
        _, log_weight = draws(picture, middle, 1.5 * wide, jax.random.fold_in(key, 2), 1000)
        return jax.nn.logsumexp(log_weight) - jnp.log(1000)

    keys = jax.random.split(key, len(x))
    return jax.lax.map(lambda a: one(*a), (x, on_grid, keys))
