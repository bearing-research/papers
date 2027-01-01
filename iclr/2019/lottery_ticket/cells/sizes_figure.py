# @name Winning tickets, and small networks that did not win
import matplotlib.pyplot as plt

plt.style.use("strata")
SIZES_SHOWN = [100, 51, 21, 13, 7, 3.5]


def draw_sizes(runs, kinds):
    """The line is the average of the trials, the band goes from the lowest to the highest."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), layout="constrained")
    measures = {
        "best step": "steps until the best step",
        "test at best": "new digits right at the best step, %",
        "test at end": "new digits right at the end, %",
    }
    for ax, (measure, title) in zip(axes, measures.items(), strict=True):
        for color, kind in enumerate(kinds):
            # Every one of them starts from the whole network.
            rows = runs[
                (runs["network"] == kind)
                | ((runs["network"] == "winning ticket") & (runs["round"] == 0))
            ]
            at = rows.groupby("round")[[measure, "left, %"]].agg(["mean", "min", "max"])
            left, seen = at["left, %"]["mean"], at[measure]
            ax.plot(left, seen["mean"], "o-", color=f"C{color}", label=kind, markersize=4)
            ax.fill_between(left, seen["min"], seen["max"], color=f"C{color}", alpha=0.15, lw=0)
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_xticks(SIZES_SHOWN, [str(size) for size in SIZES_SHOWN])
        ax.minorticks_off()
        ax.set_xlabel("weights left, %")
        ax.set_title(title)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=len(kinds))
    return fig


draw_sizes(runs, ["winning ticket", "new first weights", "random places"])
