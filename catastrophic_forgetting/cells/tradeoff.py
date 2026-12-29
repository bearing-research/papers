# @name Keep the old, or learn the new
# After all three tasks, with springs of every strength: how much of A is left, and how well
# B and C were learned. The top right corner is where nothing is lost.
import matplotlib.pyplot as plt

plt.style.use("strata")


def draw_tradeoff(ends):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    wide = ends.pivot(index=["method", "strength"], columns="task", values="after C")
    for method, marks in wide.groupby("method", sort=False):
        marks = marks.droplevel("method").sort_index()
        new = marks[["B", "C"]].min(axis=1)
        ax.plot(marks["A"], new, "o-", color=COLORS[method], label=method, lw=1)
        for strength, a, b in zip(marks.index, marks["A"], new, strict=True):
            if method != "plain":
                # EWC's labels go above the line, but 1000 is right beside 100.
                above = method == "EWC" and strength != 1000
                ax.annotate(
                    f"{strength:g}",
                    (a, b),
                    xytext=(0, 7) if above else (0, -14),
                    textcoords="offset points",
                    ha="center",
                )
    ax.margins(x=0.08, y=0.08)
    ax.set_xlabel("task A right after learning all three, %")
    ax.set_title("The worse of tasks B and C, % right (numbers: strength of the springs)")
    ax.legend(loc="lower left")
    fig.tight_layout()
    return fig


draw_tradeoff(three_ends)
