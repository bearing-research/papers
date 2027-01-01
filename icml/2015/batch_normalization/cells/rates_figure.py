# @name Learning rates and first weights
def draw_rates():
    plt.style.use("strata")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained", sharey=True)
    own = KINDS["plain"][2]
    for normed, color in ((False, "C1"), (True, "C0")):
        name = "normalized" if normed else "plain"
        of = "" if normed else " of the rate"
        kinds = (
            (f"{name}, a tenth{of}", 0.1),
            (name, 1),
            (f"{name}, 5 times" + ("" if normed else " the rate"), 5),
            (f"{name}, 30 times", 30),
        )
        ends = [on_average.loc[kind, "right at the end"] for kind, _ in kinds]
        rates = [times * own for _, times in kinds]
        axes[0].plot(rates, ends, "o-", color=color, label=name)
        widths = [width for width in WIDTHS if width != "fitted"]
        here = tried[(tried["normalized"] == normed) & (tried["rate"] == own)]
        ends = [here.loc[here["first weights"] == width, "right"].item() for width in widths]
        axes[1].plot(widths, ends, "o-", color=color, label=name)
    axes[0].set(xscale="log", xlabel="learning rate", ylabel="right, %", ylim=(89.5, 98.5))
    axes[0].set_title("After 50,000 steps (plain at the highest rate: 10%)")
    axes[1].set(xscale="log", xlabel="width of the first weights")
    axes[1].set_title("After 25,000 steps, one start")
    axes[0].legend(loc="lower left")
    return fig


draw_rates()
