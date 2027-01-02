# @name How much of each map is left
MAP_COLORS = dict(
    zip(
        photo_maps[0],
        ("#0f766e", "#65a30d", "#a16207", "#ea580c", "#3b82f6", "#6d28d9", "#db2777"),
        strict=True,
    )
)


def draw_alike():
    plt.style.use("strata")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained", sharey=True)
    for axis, signs in zip(axes, ("with signs", "without"), strict=True):
        for how, color in MAP_COLORS.items():
            left = [wiped_means.loc[(stage, how), signs] for stage in STAGES]
            axis.plot(range(len(STAGES)), left, "o-", color=color, label=how)
        axis.set_xticks(range(len(STAGES)), [s.replace(" before", "\nbefore") for s in STAGES])
        axis.tick_params(axis="x", labelsize=8)
        axis.set_title(f"Alike to the map before wiping, {signs.split()[0]} signs")
    axes[0].set_ylabel("rank correlation, ten photos")
    axes[1].legend(fontsize=8)
    return fig


draw_alike()
