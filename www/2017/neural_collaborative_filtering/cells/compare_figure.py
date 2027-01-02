# @name Side by side
import matplotlib.pyplot as plt

WAY_LOOKS = {
    "NeuMF": ("#3b82f6", "o-"),
    "GMF": ("#0f766e", "o-"),
    "MLP": ("#6d28d9", "o-"),
    "plain product": ("#c2410c", "s--"),
    "eALS": ("#a16207", "s--"),
    "BPR": ("#78716c", "s--"),
}


def draw_ways():
    plt.style.use("strata")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    for axis, table, title in (
        (axes[0], by_size, "The film left out is in the first ten of 100"),
        (axes[1], among_table, "In the first ten of all films"),
    ):
        wide = table[table["factors"].isin(FACTORS)].pivot_table(
            index="factors", columns="way", values="hits"
        )
        for way, (color, style) in WAY_LOOKS.items():
            axis.plot(wide.index.astype(str), wide[way], style, color=color, label=way)
        axis.set(title=title, xlabel="factors", ylabel="share of people")
    axes[0].legend(ncols=2)
    return fig


draw_ways()
