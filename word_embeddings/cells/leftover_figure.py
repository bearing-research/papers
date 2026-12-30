# @name Gender among other directions
import matplotlib.pyplot as plt

plt.style.use("strata")


def draw_leftover(leftover):
    names = leftover["embedding"].unique()
    fig, axes = plt.subplots(1, len(names), figsize=(11, 4.4), sharex=True, sharey=True)
    looks = {
        "random direction": dict(color="C2", marker="o", s=26, alpha=0.7),
        "two random words": dict(color="C1", marker="^", s=30, alpha=0.7),
        "gender": dict(color="C0", marker="D", s=90),
    }
    for ax, name in zip(axes, names, strict=True):
        rows = leftover[leftover["embedding"] == name].set_index("taken out")
        for kind, look in looks.items():
            some = rows.loc[[kind]]
            ax.scatter(some["grouped right, %"], some["learned, right, %"], label=kind, **look)
        ax.set_title(name)
        ax.set_xlabel("grouped right, %")
    axes[0].set_ylabel("learned, right on new words, %")
    axes[-1].legend(title="direction taken out", loc="lower left")
    fig.suptitle("After a direction is taken out, can its two sides still be told? 50% is chance")
    fig.tight_layout()
    return fig


draw_leftover(leftover)
