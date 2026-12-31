# @name Twenty points on a curve
import matplotlib.pyplot as plt


def draw_toy(seed=0):
    """Learn a curve from 20 points between -4 and 4, and ask about -6 to 6."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-4, 4, 20)
    y = x**3 + rng.normal(0, 3, 20)
    size, scale = x.std(), y.std()
    known = jnp.array(x[None, :, None] / size), jnp.array((y[None] - y.mean()) / scale)
    ask = np.linspace(-6, 6, 200)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True, layout="constrained")
    shown = (("squares", 5, "Five, on squares"), ("log score", 1, "One, on the log score"))
    shown += (("log score", 5, "Five, on the log score"),)
    for ax, (kind, count, title) in zip(axes, shown, strict=True):
        nets = learn("toy", kind, *known, (0.01,), nets=count, epochs=1000)
        nets = jax.tree.map(lambda w: w[0, 0, 0], nets)
        middle, variance = together(nets, kind, jnp.array(ask[:, None] / size))
        middle, sure = np.asarray(middle) * scale + y.mean(), np.sqrt(variance) * scale
        ax.fill_between(ask, middle - 3 * sure, middle + 3 * sure, alpha=0.25, lw=0)
        ax.plot(ask, middle, label="what they say, give or take three spreads")
        ax.plot(ask, ask**3, color="0.4", ls=":", label="the curve")
        ax.plot(x, y, ".", color="0.2", label="the points")
        ax.set_title(title)
        ax.set_ylim(-250, 250)
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, fontsize=9
    )
    return fig


plt.style.use("strata")
draw_toy()
