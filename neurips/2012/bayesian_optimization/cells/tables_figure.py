# @name The paper's figures 4 and 5, again
def draw_tables():
    plt.style.use("strata")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    colors = COLORS | {"GP, squared exponential": "C5", "GP, per second": "C4"}
    for ax, (problem, runs) in zip(axes, grid_runs.items(), strict=True):
        tries = GRID_TRIES[problem]
        for name, found in runs.items():
            middle = np.mean([best[:tries] for best, _ in found], axis=0)
            ax.plot(np.arange(1, tries + 1), middle, color=colors[name], label=name)
        low = paper_grids[problem]["result"].min()
        ax.axhline(low, color="gray", lw=1, ls=":", label="the best of the table")
        ax.set(title=problem.capitalize(), xlabel="tries", ylabel="lowest result so far")
        ax.legend()
    axes[0].set_ylim(1260, 1350)
    axes[1].set_ylim(0.24, 0.28)
    return fig


draw_tables()
