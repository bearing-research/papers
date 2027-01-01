# @name The paper's figure 1, again
import matplotlib.pyplot as plt


def own_best(rule, chance=False):
    """The size of step with the lowest average regret, on one of the two problems."""

    def regret_of(size):
        runs = chanced[rule, size] if chance else [turned[rule, size]]
        return np.mean([regrets[-1] for _, regrets in runs])

    return min(SIZES, key=regret_of)


def draw_worst():
    plt.style.use("strata")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    shown = {"Adam": "C1", "AMSGrad": "C0", "AdamNC": "C2"}
    for rule, color in shown.items():
        places, regrets = turned[rule, own_best(rule)]
        steps = np.linspace(0, TURNS / 1e6, len(places) + 1)[1:]
        axes[0].plot(steps, regrets, color=color, label=rule)
        axes[1].plot(steps, places, color=color)
        places = chanced[rule, own_best(rule, chance=True)][0][0]
        axes[2].plot(np.linspace(0, CHANCES / 1e6, len(places) + 1)[1:], places, color=color, lw=1)
    axes[0].set(title="In turn: average regret", ylim=0, xlabel="million steps")
    axes[1].set(title="In turn: where the number is", ylim=(-1.1, 1.1), xlabel="million steps")
    axes[2].set(title="By chance: where it is", ylim=(-1.1, 1.1), xlabel="million steps")
    axes[0].legend()
    return fig


draw_worst()
