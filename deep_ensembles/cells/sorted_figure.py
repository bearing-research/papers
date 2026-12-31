# @name More networks, fewer mistakes
plt.style.use("strata")


def draw_sorted(rows):
    names = {
        "plain": "networks",
        "pushed": "networks, pushed pictures",
        "dropout 0.1": "dropout of a tenth",
    }
    asked = {
        "wrong": "told wrong, %",
        "surprise": "surprise",
        "unsure of strangers": "how unsure of letters",
    }
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    for ax, (measure, label) in zip(axes, asked.items(), strict=True):
        for way, name in names.items():
            some = rows[rows["way"] == way].groupby("networks")[measure].mean()
            ax.plot(some.index, some, marker="o", label=name)
        ax.set_xlabel("networks, or passes")
        ax.set_xticks(MANY)
        ax.set_title(label)
    axes[0].legend(fontsize=8)
    return fig


draw_sorted(digit_groups)
