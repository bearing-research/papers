# @name It is the spread that counts

SHAPE_COLORS = dict(zip(SHAPES, ("#0f766e", "#c2410c", "#6d28d9", "#a16207")))


def draw_spreads():
    plt.style.use("strata")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for axis, kind in zip(axes, KINDS, strict=True):
        runs = spread_runs[spread_runs["kind"] == kind]
        for shape, color in SHAPE_COLORS.items():
            some = runs[runs["drawn"] == shape]
            axis.loglog(some["spread"], some["error"], "o", ms=5, color=color, label=shape)
        axis.axhline(
            runs[runs["drawn"] == "all of them"]["error"].mean(),
            color="0.5",
            ls="--",
            label="all 512",
        )
        axis.set(title=f"waves fading as 1 / turns^{kind}", xlabel="spread of the 16 waves drawn")
    axes[0].set_ylabel("error between the points shown")
    axes[0].legend(fontsize=8)
    return fig


draw_spreads()
