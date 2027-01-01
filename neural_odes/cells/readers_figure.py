# @name What the solver does
import matplotlib.pyplot as plt


def draw_looks():
    plt.style.use("strata")
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4), layout="constrained")
    for _, one in by_tolerance.groupby("start"):
        axes[0].plot(one["looks there"], one["off by"], "o-", color="C0")
        axes[1].plot(one["looks there"], one["looks back"], "o-", color="C0")
    most = by_tolerance["looks there"].max()
    axes[1].plot([0, most], [0, most], ":", color="gray")
    axes[0].set(yscale="log", xlabel="looks at the slope", title="How far off the end is")
    axes[1].set(xlabel="looks on the way there", title="Looks on the way back")
    for seed in range(3):
        looks = readers["flow", seed][1]
        axes[2].plot(np.linspace(0, TEACH, len(looks) + 1)[1:], looks, color="C0")
    axes[2].set(xlabel="step of learning", title="Looks, as it learns")
    for color, (way, one) in zip(("C0", "C1"), kept.groupby("way back"), strict=True):
        axes[3].plot(one["looks there"], one["MB"], "o-", color=color, label=way)

    axes[3].set(xlabel="looks at the slope", title="Memory for the way back, MB", ylim=0)
    axes[3].legend()
    return fig


draw_looks()
