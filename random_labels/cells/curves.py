# @name Figure 1, with the plain network
import matplotlib.pyplot as plt

plt.style.use("strata")


def draw_growth(networks, growth):
    fig, (left, middle, right_one) = plt.subplots(1, 3, figsize=(12, 3.8))
    runs = networks[(networks["network"] == SMALL) & (networks["decay"] == 0)]
    for label, pictures, wrong, color in (
        ("right labels", "photos", 0, "C0"),
        ("random labels", "photos", 1, "C1"),
        ("shuffled pixels", "shuffled", 0, "C2"),
        ("gaussian noise", "gaussian", 0, "C3"),
    ):
        run = runs[(runs["pictures"] == pictures) & (runs["wrong"] == wrong)]
        style = ":" if pictures == "shuffled" else "-"
        left.plot(run["pass"], run["loss"], style, color=color, label=label)
    left.set_title("Loss in training")
    left.set_xlabel("passes over the photos")
    left.set_ylim(0, 2.6)
    left.legend()
    for ax, column, title in (
        (middle, "times longer", "Times longer to fit"),
        (right_one, "test error", "New photos wrong, %"),
    ):
        ax.plot(growth[column], "o-", color="C0", label="here")
        ax.plot(PAPER_FIGURE[column], ":", color="C0", label="the paper")
        ax.set_title(title)
        ax.set_xlabel("share of labels made random")
        ax.legend(loc="lower right")
    middle.set_ylim(0, 3)
    right_one.set_ylim(0, 100)
    fig.tight_layout()
    return fig


draw_growth(networks, growth)
