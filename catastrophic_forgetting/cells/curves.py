# @name Figure 3A: the first task, as two more are learned
import matplotlib.pyplot as plt

plt.style.use("strata")
# The strengths that come closest to the paper's drawing.
STRENGTH = {"plain": 0, "equal springs": 0.1, "EWC": 100}
COLORS = {"EWC": "C1", "equal springs": "C2", "plain": "C0"}


def draw_three(three):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for number, (ax, name) in enumerate(zip(axes, "ABC", strict=True), start=1):
        for method, color in COLORS.items():
            wanted = (three["method"] == method) & (three["strength"] == STRENGTH[method])
            line = three[wanted & (three["task"] == number)]
            ax.plot(line["epoch"], line["right"], color=color, label=method)
        for end in (PASSES, 2 * PASSES):
            ax.axvline(end, color="0.7", lw=1, ls="--")
        ax.set_xlim(0, 3 * PASSES)
        ax.set_ylim(75, 100)
        middles = [PASSES * (n + 0.5) for n in range(3)]
        ax.set_xticks(middles, ["learning A", "learning B", "learning C"])
        ax.set_title(f"Task {name}: test pictures right, %")
    axes[0].legend(loc="lower left")
    fig.tight_layout()
    return fig


draw_three(three)
