# @name A lighthouse, or what is left of it
import matplotlib.pyplot as plt

DRAWN = ("slope", "integrated gradients", "guided backpropagation", "GradCAM", "guided GradCAM")
DRAWN_STAGES = ("nothing", "last layer", "and the two before it", "everything")


def draw_wiped():
    plt.style.use("strata")
    fig, axes = plt.subplots(len(DRAWN), 5, figsize=(8, 8.3), layout="constrained")
    for line, how in zip(axes, DRAWN, strict=True):
        line[0].axis("off")
        line[0].text(0.5, 0.5, how.replace(" ", "\n"), ha="center", va="center", fontsize=10)
        for axis, stage in zip(line[1:], DRAWN_STAGES, strict=True):
            marks = shown_maps[stage, how]
            axis.imshow(np.clip(marks / np.quantile(marks, 0.99), 0, 1), cmap="gray")
            if how == DRAWN[0]:
                axis.set_title(f"wiped: {stage}", fontsize=8)
            axis.set(xticks=[], yticks=[])
    return fig


draw_wiped()
