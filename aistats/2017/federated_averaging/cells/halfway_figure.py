# @name Between two networks
import matplotlib.pyplot as plt


def draw_mixes():
    plt.style.use("strata")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    titles = {"their own": "Each from its own start", "the same": "Both from the same start"}
    for axis, (start, title) in zip(axes, titles.items(), strict=True):
        for pair, some in mixes[mixes["start from"] == start].groupby("pair"):
            axis.plot(some["share"], some["loss"], "o-", ms=3, label=f"pair {pair + 1}")
        for end in (0, 1):
            axis.axvline(end, color="0.7", lw=1, ls="--")
        axis.set(
            title=title,
            xlabel="share of the first network",
        )
    axes[0].set_ylabel("loss on all the digits")
    axes[1].legend()
    return fig


draw_mixes()
