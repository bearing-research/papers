# @name A tree in a disk
import matplotlib.pyplot as plt


def line_between(one, other, steps=40):
    """The shortest way between two places of the ball, which bends toward the middle."""
    a, b = complex(*one), complex(*other)
    turned = (b - a) / (1 - a.conjugate() * b)
    along = np.tanh(np.linspace(0, 1, steps) * np.arctanh(min(abs(turned), 1 - 1e-12)))
    way = along * turned / abs(turned)
    way = (way + a) / (1 + a.conjugate() * way)
    return way.real, way.imag


def draw_mammals():
    plt.style.use("strata")
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(14, 7), layout="constrained", width_ratios=(1, 1)
    )
    left.add_patch(plt.Circle((0, 0), 1, fill=False, color="0.6"))
    for low, number in enumerate(inside):
        for up in above[number]:
            if number_of[up] >= 0:
                left.plot(
                    *line_between(mammal_places[low], mammal_places[number_of[up]]),
                    color="#3b82f6",
                    lw=0.4,
                    alpha=0.6,
                )
    below = np.bincount(mammal_links[:, 1], minlength=len(inside))
    left.plot(*mammal_places.T, ".", color="0.25", ms=2)
    for one in np.argsort(-below)[:16]:
        left.annotate(
            words[inside[one]][0].replace("_", " "),
            mammal_places[one],
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "0.8", "alpha": 0.9},
        )
    left.set(
        title=f"{len(inside):,} mammals in two dimensions", xticks=[], yticks=[], aspect="equal"
    )
    left.axis("off")
    right.set_title("All nouns: how well the places give back the tree")
    wide = noun_runs.pivot(index="dimensions", columns="space", values="MAP")
    for space, color in zip(SPACES, ("#3b82f6", "#a8a29e", "#c2410c", "#6d28d9"), strict=True):
        some = wide[space].dropna()
        right.plot(some.index.astype(str), some, "o-", color=color, label=space)
    right.set(xlabel="dimensions", ylabel="MAP", ylim=(0, 1))
    right.legend()
    return fig


draw_mammals()
