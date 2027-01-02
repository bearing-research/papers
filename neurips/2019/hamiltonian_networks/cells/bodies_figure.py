# @name Two orbits
def draw_bodies():
    plt.style.use("strata")
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), layout="constrained")
    which = 0
    for axis, name in zip(axes, ("true", "direct", "Hamiltonian"), strict=False):
        path = body_paths[name] if name == "true" else body_paths[name][0]
        for body in (0, 1):
            axis.plot(path[which, :, body], path[which, :, 2 + body], color=f"C{body}")
        axis.set(
            title=f"{name}, 25 units of time", aspect="equal", xlim=(-2.5, 2.5), ylim=(-2.5, 2.5)
        )
    moments = np.linspace(0, 25, 251)
    for name in ("direct", "Hamiltonian"):
        astray = energy_of_two(body_paths[name]) - energy_of_two(body_paths["true"])
        axes[3].plot(moments, np.median(np.abs(astray), (0, 1)), color=COLORS[name], label=name)
    axes[3].set(title="Energy, off by (middle run)", xlabel="time", yscale="log")
    axes[3].legend()
    return fig


draw_bodies()
