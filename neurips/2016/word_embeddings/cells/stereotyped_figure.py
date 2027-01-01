# @name Before and after
import matplotlib.pyplot as plt

plt.style.use("strata")


def draw_stereotyped(best, last):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    for color, fix, label in (("C0", "as trained", "as trained"), ("C1", "hard", "debiased")):
        rows = best[best["fix"] == fix].sort_values("rank")
        left.plot(rows["rank"], (rows["stereotype"] >= 6).cumsum(), color=color, label=label)
        right.plot(rows["rank"], rows["score"], color=color, label=label)
    left.set_title("Stereotypes, said 6 or more of ten people")
    right.axhline(last, color="gray", lw=1, ls=":")
    right.set_title("How well the pair points along she - he")
    right.set_ylim(0, 1.05)
    for ax in (left, right):
        ax.set_xlabel("pairs taken, best first")
        ax.legend()
    fig.tight_layout()
    return fig


draw_stereotyped(best, last)
