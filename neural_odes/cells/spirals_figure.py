# @name Three spirals, foretold from 30 points
def draw_foretold():
    plt.style.use("strata")
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5), layout="constrained")
    seen, true, _ = spirals["test"]
    times = pick_times(jax.random.key(5), len(seen), 30)
    for row, which in zip(axes, FORESEERS, strict=True):
        guess = next(
            one["guess"]
            for one in foreseen
            if (one["which"], one["points seen"], one["start"]) == (which, 30, 0)
        )
        for n, ax in enumerate(row):
            ax.plot(*true[n].T, color="gray", lw=1, label="the true path")
            ax.plot(*seen[n][times[n]].T, ".", color="C2", label="seen")
            ax.plot(*guess[n].T, color="C0" if which == "latent ODE" else "C1", label="foretold")
            ax.set(title=which, xticks=[], yticks=[])
    lines, names = axes[0, 0].get_legend_handles_labels()
    lines.append(axes[1, 0].lines[2])
    names[2:] = [f"foretold by the {which}" for which in FORESEERS]
    fig.legend(lines, names, loc="outside lower center", ncols=4)
    return fig


draw_foretold()
