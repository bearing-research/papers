# @name Round and round
import matplotlib.pyplot as plt

COLORS = {"true": "gray", "direct": "C1", "Hamiltonian": "C0", "acceleration": "C2"}


def draw_runs():
    """The run that begins with the most energy, and how far the energy of all runs strays."""
    plt.style.use("strata")
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), layout="constrained")
    moments = np.linspace(0, SPAN, 201)
    for (system, energy), (left, right) in zip(ENERGY.items(), axes.reshape(2, 2), strict=True):
        truth = paths[system, "true"]
        which = energy(truth[:, 0, 0], truth[:, 0, 1]).argmax()
        for name in ("true", "direct", "Hamiltonian"):
            path = truth if name == "true" else paths[system, name][0]
            left.plot(path[which, :, 0], path[which, :, 1], color=COLORS[name], lw=0.8)
        left.set(title=f"The {system}", xlabel="place", ylabel="momentum")
        for name in ("direct", "Hamiltonian"):
            path = paths[system, name]
            astray = energy(path[..., 0], path[..., 1]) - energy(truth[..., 0], truth[..., 1])
            right.plot(moments, np.sqrt((astray**2).mean((0, 1))), color=COLORS[name], label=name)
        right.set(title="Energy, off by", xlabel="time")
    axes[1].legend(loc="upper left")
    return fig


draw_runs()
