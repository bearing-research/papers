# @name How near, for how many runs
import matplotlib.pyplot as plt

COLORS = {
    "Kernel SHAP": "C0",
    "Kernel SHAP, no lasso": "C2",
    "Shapley sampling": "C1",
    "LIME": "C3",
    "LIME, with the lasso": "C4",
}


def draw_near():
    plt.style.use("strata")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    for ax, name in zip(axes, TREES, strict=True):
        for method, color in COLORS.items():
            ax.plot(RUNS, near[name, method], "o-", ms=4, color=color, label=method)
        ax.set(title=f"A tree that uses {name}", xlabel="runs of the model", ylim=0)
    axes[0].set_ylabel("error, % of all credit")
    axes[1].set_ylim(0, 160)
    axes[1].legend()
    return fig


draw_near()
