# @name Where they end up
import matplotlib.pyplot as plt

plt.style.use("strata")


def draw_convex(convex, size=1.0):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    some = convex[convex["step size"] == size]
    for (name, run), color in zip(
        some.groupby("method", sort=False), ("C3", "C0", "C1", "C2"), strict=True
    ):
        left.semilogx(run["steps"], run["x"], color=color, label=name)
        right.loglog(run["steps"], run["paid too much per step"], color=color, label=name)
    left.set_title("Where x is. Best is -1, worst is 1")
    right.axhline(20 / 101, color="gray", lw=1, ls=":")
    right.set_title("Paid too much, per step. Dotted: always at 1")
    for ax in (left, right):
        ax.set_xlabel("steps")
    right.legend()  # for both
    fig.tight_layout()
    return fig


draw_convex(convex)
