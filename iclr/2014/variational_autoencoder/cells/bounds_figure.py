# @name The bound while learning
import matplotlib.pyplot as plt

plt.style.use("strata")
COLORS = {"the paper's way": "C0", "wake and sleep": "C1", "Monte Carlo EM": "C2"}


def draw_bounds(rows):
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.6), sharey=True)
    for ax, (latent, some) in zip(axes, rows.groupby("latent"), strict=True):
        for way, path in some.groupby("way"):
            ax.plot(path["millions"], path["new"], color=COLORS[way], label=way)
            ax.plot(path["millions"], path["learned from"], color=COLORS[way], ls=":", lw=1.2)
        ax.set_title(f"{latent} latent")
        ax.set_xlabel("millions of digits seen")
    axes.flat[0].set_ylim(-170, -95)
    axes.flat[0].set_ylabel("bound (dotted: learned from)")
    axes.flat[4].legend(loc="center right")
    fig.tight_layout()
    return fig


draw_bounds(bounds)
