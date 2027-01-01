# @name Photos, step by step
def draw_photos():
    plt.style.use("strata")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained", sharey=True)
    lines = ("-", "--", ":", "-.")
    for ax, bend in zip(axes, BENDS, strict=True):
        for normed, color in ((True, "C0"), (False, "C1")):
            runs_here = [
                one
                for one in shown
                if (one["bend"], one["normalized"], one["steps"]) == (bend, normed, LONG)
            ]
            runs_here.sort(key=lambda one: -one["held back"][-1])
            for one, line in zip(runs_here, lines, strict=False):
                name = f"{'normalized' if normed else 'plain'}, rate {one['rate']:g}"
                steps = LONG / 40 * np.arange(1, 41)
                ax.plot(steps, one["held back"], line, color=color, lw=1.5, label=name)
        ax.set(title=f"With {bend}", xlabel="step")
        ax.legend(loc="lower right" if bend == "ReLU" else "center right", fontsize=8)
    axes[0].set_ylabel("photos held back, right, %")
    return fig


draw_photos()
