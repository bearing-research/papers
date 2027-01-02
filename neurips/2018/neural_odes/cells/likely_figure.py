# @name Circles and moons, as each way sees them
def draw_likely():
    plt.style.use("strata")
    fig, axes = plt.subplots(2, 3, figsize=(9, 6), layout="constrained")
    fine = jnp.linspace(-4, 4, 200)
    grid = jnp.stack(jnp.meshgrid(fine, fine), -1).reshape(-1, 2)
    for row, (name, draw) in zip(axes, POINTS.items(), strict=True):
        row[0].plot(*np.asarray(draw(jax.random.key(3), 4000)).T, ".", ms=1, color="C0")
        row[0].set(title=name, xlim=(-4, 4), ylim=(-4, 4), aspect="equal")
        for ax, way in zip(row[1:], BENDERS, strict=True):
            net = next(
                one["net"]
                for one in likely
                if (one["way"], one["points"], one["start"]) == (way, name, 0)
            )
            if way == "continuous":
                start, room = flowed(net, grid, True)
            else:
                start, room = planar(net, grid)
            thick = np.exp(bell(start) + room).reshape(200, 200)
            ax.imshow(thick, origin="lower", extent=(-4, 4, -4, 4), cmap="viridis", vmax=0.5)
            ax.set_title(way)
        for ax in row:
            ax.set(xticks=[], yticks=[])
    return fig


draw_likely()
