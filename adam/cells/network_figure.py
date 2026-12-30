# @name The network, pass by pass
import matplotlib.pyplot as plt

plt.style.use("strata")


def draw_network(runs, table):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    for who, best in table.iterrows():
        run = runs[(runs["who"] == who) & (runs["size"] == best["size"])]
        left.semilogy(run["pass"], run["cost"], color=COLORS[who], label=who)
        right.plot(run["pass"], run["wrong on new, %"], color=COLORS[who], label=who)
    left.set_title("Training cost")
    right.set_title("New digits wrong, %")
    right.set_ylim(1, 4)
    for ax in (left, right):
        ax.set_xlabel("passes over the digits")
        ax.legend()
    fig.tight_layout()
    return fig


draw_network(deep_runs, network_table)
