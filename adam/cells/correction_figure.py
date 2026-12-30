# @name With and without the correction
import matplotlib.pyplot as plt

plt.style.use("strata")


def draw_correction(correction):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True, sharey=True)
    for (beta1, beta2), ax in zip(
        [(a, b) for a in (0.0, 0.9) for b in (0.99, 0.999, 0.9999)], axes.flat, strict=True
    ):
        some = correction[(correction["beta1"] == beta1) & (correction["beta2"] == beta2)]
        for (name, run), look in zip(some.groupby("correct"), ("o-", "s--"), strict=True):
            run = run[np.isfinite(run["cost"])]
            ax.semilogx(run["size"], run["cost"], look, label=name)
        ax.set_title(f"beta1 {beta1:g}, beta2 {beta2:g}")
        ax.set_ylim(100, 260)
    for ax in axes[1]:
        ax.set_xlabel("step size")
    for ax in axes[:, 0]:
        ax.set_ylabel("cost of a digit")
    axes[0, 0].legend()
    fig.tight_layout()
    return fig


draw_correction(correction)
