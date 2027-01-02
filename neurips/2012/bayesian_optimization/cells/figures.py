# @name The paper's figure 3, again
import matplotlib.pyplot as plt

COLORS = {"GP, averaged": "C0", "GP, best guess": "C2", "tree-Parzen": "C1", "by chance": "C3"}


def draw_searches():
    plt.style.use("strata")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    for name, color in COLORS.items():
        axes[0].plot(np.arange(1, 51), hill_bests[name].mean(axis=0), color=color, label=name)
        axes[1].plot(
            np.arange(1, TRIES + 1), 100 * digit_bests[name].mean(axis=0), color=color, label=name
        )
    clock = np.linspace(0, by_then["GP, averaged"][0][-1], 200)[1:]
    for name, color in (("GP, averaged", "C0"), ("GP, per second", "C4"), ("by chance", "C3")):
        axes[2].plot(clock / 60, 100 * at_time(name, clock).mean(axis=0), color=color, label=name)
    axes[0].set(title="Branin-Hoo", xlabel="tries", ylabel="lowest value so far", ylim=(0, 12))
    axes[1].set(title="Digits", xlabel="tries", ylabel="lowest error so far, %", ylim=(8, 10))
    axes[2].set(title="Digits, by the clock", xlabel="minutes of learning", ylim=(8, 10))
    for ax in axes:
        ax.legend()
    return fig


draw_searches()
