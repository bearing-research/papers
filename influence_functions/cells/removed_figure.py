# @name Predicted, and what happened
import matplotlib.pyplot as plt

plt.style.use("strata")


def against(ax, said, actual, title):
    reach = 1.1 * max(abs(said).max(), abs(actual).max())
    ax.plot([-reach, reach], [-reach, reach], color="0.75", lw=1, zorder=0)
    ax.scatter(actual, said, s=12, alpha=0.6)
    ax.set_title(title)
    ax.set_xlabel("what happened to the loss")


def draw_removed(ten_rows, net_rows):
    fig, (one, two, three) = plt.subplots(1, 3, figsize=(12, 4))
    against(one, ten_rows["predicted"], ten_rows["actual"], "Softmax")
    against(two, ten_rows["quick, 10 repeats"], ten_rows["actual"], "Softmax, the quick way")
    against(three, net_rows["predicted"], net_rows["actual"], "Convolutional network")
    one.set_ylabel("what the formula says")
    fig.tight_layout()
    return fig


draw_removed(removed, net_removed[net_removed["more steps"] == 1000])
