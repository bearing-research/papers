# @name The shapes, as each way makes them
def draw_shapes():
    plt.style.use("strata")
    fig, axes = plt.subplots(3, 7, figsize=(13, 5.8), layout="constrained")
    for row, (shape, log_of) in zip(axes, SHAPES.items(), strict=True):
        row[0].imshow(np.exp(log_of(GRID)).T, origin="lower", extent=(-8, 8, -8, 8), cmap="viridis")
        row[0].set_title(shape)
        panels = [(way, size) for way in BENDERS for size in (2, 8, 32)]
        for ax, (way, size) in zip(row[1:], panels, strict=True):
            made = next(
                one
                for one in matched
                if (one["way"], one["size"], one["shape"], one["start"]) == (way, size, shape, 0)
            )
            ax.plot(*made["points"].T, ".", ms=1, color="C0" if way == "continuous" else "C1")
            ax.set_title(f"{way}, {size}: {made['off by']:.2f}", fontsize=8)
            ax.set_aspect("equal")
        for ax in row:
            ax.set(xlim=(-5, 5), ylim=(-5, 5), xticks=[], yticks=[])
    return fig


draw_shapes()
