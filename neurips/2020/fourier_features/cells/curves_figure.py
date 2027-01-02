# @name Too little, too much, and about right
import matplotlib.pyplot as plt

CURVE_COLORS = dict(zip([*FADING, "no waves"], ("#c2410c", "#0f766e", "#6d28d9", "#57534e")))


def draw_curves():
    plt.style.use("strata")
    fig, axes = plt.subplots(2, 4, figsize=(14, 6), layout="constrained")
    times = np.linspace(0, STEPS, LOOKS)
    for top, bottom, name in zip(*axes, CURVE_COLORS, strict=True):
        run = learned_curves[name, 0]
        top.plot(places[:, 0], run["curve"], color="0.7", lw=3, label="the curve")
        top.plot(places[:, 0], run["said"], color=CURVE_COLORS[name], lw=1.2, label="the network")
        top.plot(places[::TIMES, 0], run["curve"][::TIMES], "k.", ms=5, label="points shown")
        top.set(title=name, xticks=[], ylim=(-0.75, 0.75))
        for number in range(4):
            run = learned_curves[name, number]
            bottom.semilogy(
                times,
                run["shown"],
                color=CURVE_COLORS[name],
                lw=1,
                label="seen" if not number else None,
            )
            bottom.semilogy(
                times, run["shown, foretold"], "k--", lw=1, label="foretold" if not number else None
            )
        bottom.set(xlabel="steps", ylim=(1e-7, 1))
    axes[0, 0].legend(fontsize=8)
    axes[1, 0].set_ylabel("error on the points shown")
    axes[1, 3].legend()
    return fig


draw_curves()
