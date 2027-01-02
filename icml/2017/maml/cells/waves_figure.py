# @name What a few steps do
import matplotlib.pyplot as plt

plt.style.use("strata")


def one_wave(ax, weights, step, which, x, steps=(0, 1, 10)):
    grid = np.linspace(-5, 5, 200)
    ax.plot(grid, wave(which, grid), color="0.6", lw=4, alpha=0.5, label="the wave")
    for n, color in zip(steps, ("C2", "C1", "C0"), strict=True):
        learned = adapted(weights, x, wave(which, x), step, n)
        name = "the start" if n == 0 else f"after {n} step{'s' * (n > 1)}"
        ax.plot(grid, net(learned, grid), color=color, lw=1.5, label=name)
    ax.scatter(x, wave(which, x), color="black", s=22, zorder=3, label="what it was shown")


sizes = (
    curves[curves["points"] == 10].groupby(["start", "right half only"])["size of steps"].first()
)
fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, sharey=True)
points = {
    "ten points anywhere": np.random.default_rng(4).uniform(-5, 5, 10),
    "ten points in the right half": np.random.default_rng(5).uniform(0, 5, 10),
}
for line, (name, weights) in zip(axes, starts.items(), strict=True):
    for ax, half, (where, x) in zip(line, (False, True), points.items(), strict=True):
        one_wave(ax, weights, sizes[name, half], np.array([3.0, 1.0]), x)
        ax.set_title(f"{name}, {where}", fontsize=10)
axes[0, 0].legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig
