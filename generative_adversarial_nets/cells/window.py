# @name The paper's score
@jax.jit
def windows(made, new, width):
    """The log likelihood of each new picture, under a small round hill on every made one."""
    far = (made**2).sum(axis=1) + (new**2).sum(axis=1)[:, None] - 2 * new @ made.T
    hills_there = jax.nn.logsumexp(-far / (2 * width**2), axis=1) - jnp.log(len(made))
    return hills_there - new.shape[1] / 2 * jnp.log(2 * jnp.pi * width**2)


def window_score(made, new=new_pictures):
    """The average over new digits. The width is the best of 11 on 2,000 digits held back."""
    widths = np.linspace(0.1, 0.35, 11)
    tried = [float(windows(made, held[:2000], width).mean()) for width in widths]
    if not np.isfinite(tried).all():
        return {"score": np.nan, "give or take": np.nan, "width": np.nan}
    best = widths[int(np.argmax(tried))]
    each = np.concatenate([windows(made, some, best) for some in np.array_split(new, 5)])
    return {"score": float(each.mean()), "give or take": float(each.std() / np.sqrt(len(each)))} | {
        "width": float(best)
    }


@jax.jit
def nearest(some, known):
    """For each picture, the distance to the nearest known one, and which one that is."""
    far = (some**2).sum(axis=1)[:, None] + (known**2).sum(axis=1) - 2 * some @ known.T
    return jnp.sqrt(jnp.maximum(far.min(axis=1), 0)), far.argmin(axis=1)
