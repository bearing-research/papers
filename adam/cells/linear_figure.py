# @name Digits and film reviews, pass by pass
import matplotlib.pyplot as plt

plt.style.use("strata")
COLORS = {"Adam": "C0", "SGD": "C1", "AdaGrad": "C2", "RMSProp": "C3", "AdaDelta": "C4"}


def draw_linear(linear, table):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), sharex="col", sharey="col")
    keys = ["task", "method", "size", "shrinking steps"]
    for row, shrink in enumerate((True, False)):
        for ax, task in zip(axes[row], ("digits", "reviews"), strict=True):
            some = table[(table["task"] == task) & (table["shrinking steps"] == shrink)]
            for best in some.to_dict("records"):
                run = linear[(linear[keys] == [best[k] for k in keys]).all(axis=1)]
                ax.plot(
                    run["pass"],
                    run["cost"],
                    color=COLORS.get(best["who"], "gray"),
                    label=best["who"],
                )
            how = "steps shrink as 1/√t" if shrink else "steps do not shrink"
            ax.set_title(f"{task.capitalize()}, {how}")
            ax.legend()
    axes[0, 0].set_ylim(0.23, 0.6)
    axes[0, 1].set_ylim(0.23, 0.6)
    for ax in axes[1]:
        ax.set_xlabel("passes over the data")
    for ax in axes[:, 0]:
        ax.set_ylabel("training cost")
    fig.tight_layout()
    return fig


draw_linear(linear, linear_table)
