# @name The paper's figure 1, again
import matplotlib.pyplot as plt


def draw_digits():
    plt.style.use("strata")
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), layout="constrained")
    steps = 200 * np.arange(1, 251)
    drawn = {
        "normalized": ("normalized", "C0", "-"),
        "plain": ("plain", "C1", "-"),
        "normalized, a tenth": ("normalized, a tenth of the rate", "C0", ":"),
        "plain, a tenth of the rate": ("plain, a tenth of the rate", "C1", ":"),
    }
    for kind, (name, color, line) in drawn.items():
        right = [one["right"] for one in followed if one["kind"] == kind]
        axes[0].plot(steps, np.mean(right, axis=0), line, color=color, label=name)
    axes[0].set(ylim=(85, 99), title="New digits right, %", xlabel="step")
    axes[0].legend(loc="lower right", fontsize=8)
    places = np.arange(251) * 200
    panels = ("plain", "normalized", "normalized, then disturbed")
    for ax, kind in zip(axes[1:], panels, strict=True):
        given = next(one["given"] for one in followed if one["kind"] == kind and one["start"] == 0)
        for which in range(3):
            ax.plot(places, given[:, which, 0], color="C1" if kind == "plain" else "C0", lw=1)
        ax.set(title=f"One sigmoid's inputs: {kind}", xlabel="step", ylim=(-9, 9))
        ax.title.set_fontsize(9)
    return fig


draw_digits()
