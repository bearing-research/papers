# @name Time and size
import matplotlib.pyplot as plt

plt.style.use("strata")
fig, axes = plt.subplots(2, 4, figsize=(12, 6), sharey=True, sharex=True)
for down, lookups in enumerate(LOOKUPS):
    for ax, name in zip(axes[down], keys, strict=True):
        some = speeds[(speeds["keys"] == name) & (speeds["lookups"] == lookups)]
        for kind, mark in (("B-tree", "s"), ("learned", "o"), ("plain table", "^")):
            one = some[(some["index"] == kind) & (some["MB"] >= 0.002)].sort_values("MB")
            ax.plot(one["MB"], one["ns"], marker=mark, ms=5, label=kind)
        ax.set_xscale("log")
        if down == 0:
            ax.set_title(name)
        else:
            ax.set_xlabel("size, MB")
    axes[down, 0].set_ylabel(f"ns a lookup, {lookups}")
axes[0, 0].set_ylim(0)
axes[0, 0].legend(loc="lower left")
fig.tight_layout()
fig
