# @name Who buys the right thing?
import matplotlib.pyplot as plt

plt.style.use("strata")


def draw_success(shoppers, paper):
    fig, ax = plt.subplots(figsize=(9, 4))
    rows = range(len(shoppers))[::-1]
    ax.barh(rows, shoppers["right"], height=0.55, color="C0", label="here")
    said = paper["right, paper"].reindex(shoppers.index)
    ax.scatter(said, rows, color="C1", s=60, zorder=3, label="the paper")
    for people, percent, side in (
        ("average person", 50, "right"),
        ("practised person", 59.6, "left"),
    ):
        ax.axvline(percent, color="0.6", lw=1)
        ax.text(percent, len(shoppers) - 0.45, people, fontsize=8, ha=side)
    ax.set_yticks(rows, shoppers.index)
    ax.set_xlabel("instructions for which exactly the right thing was bought, %")
    ax.set_xlim(0, 75)
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


draw_success(shoppers, paper)
