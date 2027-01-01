# @name Small samples and few trees are enough
import matplotlib.pyplot as plt

plt.style.use("strata")
fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), sharey=True)
for ax, table, usual, label in (
    (axes[0], by_rows, ROWS, "rows a tree"),
    (axes[1], by_trees, TREES, "trees"),
):
    for name in table.columns:
        ax.plot(table.index, table[name], marker="o", ms=4, label=name)
    ax.axvline(usual, color="0.6", lw=1, ls="--")
    ax.set_xscale("log", base=2 if table is by_rows else 10)
    ax.set_xlabel(f"{label} (dashed: the usual {usual})")
    ax.legend(loc="lower right" if table is by_rows else "lower left")
axes[0].set_ylabel("area under the curve")
fig.tight_layout()
fig
