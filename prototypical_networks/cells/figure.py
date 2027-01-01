# @name Twenty characters, one drawing each
import matplotlib.pyplot as plt


def draw_bars():
    plt.style.use("strata")
    fig, ax = plt.subplots(figsize=(9, 4.2), layout="constrained")
    names = list(LESSONS)[:8]
    for place, (shown, color) in enumerate(((1, "C0"), (5, "C2"))):
        ends = [games[name, 20, shown] for name in names]
        error = [2 * one.std() / len(one) ** 0.5 for one in ends]
        ax.barh(
            np.arange(len(names)) + 0.38 * place - 0.19,
            [100 - one.mean() for one in ends],
            0.36,
            xerr=error,
            color=color,
            label=f"{shown} drawing{'s' if shown > 1 else ''} shown of each",
        )
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlabel("new drawings named wrong, %, among 20 new characters")
    ax.legend()
    return fig


draw_bars()
