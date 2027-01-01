# @name How often each user picks the better model
plt.style.use("strata")
SHOWN = [
    ("LIME", "submodular"),
    ("LIME", "random"),
    ("greedy", "submodular"),
    ("greedy", "random"),
]
PAPER_RIGHT = {  # its figure 8 at 10 seen, read off the axis
    "books": {
        ("LIME", "submodular"): 68,
        ("LIME", "random"): 65,
        ("greedy", "submodular"): 57,
        ("greedy", "random"): 57,
    },
    "DVDs": {
        ("LIME", "submodular"): 72,
        ("LIME", "random"): 68,
        ("greedy", "submodular"): 65,
        ("greedy", "random"): 62,
    },
}
by_look = choices.groupby(["reviews of", "explanations", "picked", "seen"])["right, %"]
right_pick = by_look.mean()


def draw_choices(right_pick):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True, layout="constrained")
    for ax, name in zip(axes, PAPER_RIGHT, strict=True):
        for color, (how, way) in enumerate(SHOWN):
            line = right_pick[name, how, way]
            ax.plot(line.index, line, color=f"C{color}", label=f"{how}, {way} pick")
            ax.plot(10, PAPER_RIGHT[name][how, way], "D", color=f"C{color}")
        for style, how in (("--", "importances"), (":", "the true count")):
            ax.axhline(right_pick[name, how, "", 0], color="0.5", ls=style, label=how)
        ax.set_title(f"{name} (diamonds: the paper at 10)")
        ax.set_xlabel("explanations seen")
    axes[0].set_ylabel("right model picked, %")
    axes[0].set_ylim(40, 90)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=6)
    return fig


draw_choices(right_pick)
