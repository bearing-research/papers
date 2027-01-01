# @name How likely new digits are, while learning
plt.style.use("strata")


def draw_marginal(rows):
    fig, (few_ax, many_ax) = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (count, some) in zip((few_ax, many_ax), rows.groupby("digits"), strict=True):
        for (way, which), path in some.groupby(["way", "of"]):
            new = which == "new"
            ax.plot(
                path["millions"],
                path["log p(x)"],
                color=COLORS[way],
                ls="-" if new else ":",
                label=way if new else None,
            )
        ax.set_title(f"{count:,} digits to learn from")
        ax.set_xlabel("millions of digits seen")
    few_ax.set_ylabel("log p(x) (dotted: learned from)")
    many_ax.legend()
    fig.tight_layout()
    return fig


draw_marginal(marginal)
