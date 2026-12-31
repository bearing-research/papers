# @name The way there, after each step
goal = jnp.array([-0.3, 0.4])
fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharex=True, sharey=True)
for ax, (name, weights) in zip(axes, walkers.items(), strict=True):
    size = float(walks.set_index("start")["first step"][name])
    for n, color in enumerate(("C2", "C1", "C0")):
        tried = try_out(weights, goal, jax.random.key(n), Walks())
        at, going = np.array(tried[0]), np.array(tried[3])
        at[going == 0] = np.nan
        ax.plot(*at[:, 0].T, color=color, lw=1.2, label=f"after {n} step{'s' * (n != 1)}")
        weights = step_from(weights, tried, size if n == 0 else size / 2)
    ax.scatter(*goal, marker="*", s=150, color="black", zorder=3, label="the place")
    ax.set_title(name, fontsize=10)
axes[0].legend(fontsize=8)
fig.tight_layout()
fig
