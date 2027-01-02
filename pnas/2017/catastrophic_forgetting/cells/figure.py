# @name Figure 3B, and the same on clothes
import matplotlib.pyplot as plt

plt.style.use("strata")


def draw_growth(growth):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    counts = np.arange(1, MANY + 1)
    lines = {"EWC": "C1", "same memory stored": "C3", "plain": "C0", "dropout": "C4"}
    for ax, pictures in ((left, "digits"), (right, "clothes")):
        for method, color in lines.items():
            if (pictures, method) in growth.index.droplevel("rate"):
                line = [after(method, n, pictures) for n in counts]
                ax.plot(counts, line, "o-", ms=4, color=color, label=method)
        ax.set_xticks(counts)
        ax.set_xlabel("tasks learned so far")
        ax.set_ylim(40, 100)
    left.plot(PAPER_TEN["EWC"], ":", color="C1", label="EWC, the paper")
    left.plot(PAPER_TEN["dropout"], ":", color="C4", label="dropout, the paper")
    left.set_title("Digits: % right, over the tasks so far")
    right.set_title("Clothes: % right, over the tasks so far")
    left.legend(loc="lower left")
    right.legend(loc="lower left")
    fig.tight_layout()
    return fig


draw_growth(growth)
