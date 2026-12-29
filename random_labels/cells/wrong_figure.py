# @name What regularization is worth
import matplotlib.pyplot as plt

plt.style.use("strata")


def draw_wrong(strengths, networks):
    fig, (left, middle, right_one) = plt.subplots(1, 3, figsize=(12, 3.8))
    colors = {0: "C0", 0.4: "C1"}
    labels = {0: "right labels", 0.4: "40% made random"}
    for ax, pictures in ((left, "digits"), (middle, "photos")):
        rows = strengths[strengths["pictures"] == pictures]
        for share, color in colors.items():
            line = rows[rows["wrong"] == share].groupby("strength")["error"].min()
            ax.plot(range(len(line)), line, "o-", color=color, label=labels[share])
        ax.set_xticks(range(len(STRENGTHS)), ["none", *(f"{s:g}" for s in STRENGTHS[1:])])
        ax.set_xlabel("strength of the regularization")
        ax.set_title(f"Kernel, new {pictures} wrong, %")
        ax.legend()
    runs = networks[(networks["network"] == SMALL) & (networks["pictures"] == "photos")]
    for share, color in colors.items():
        run = runs[(runs["wrong"] == share) & (runs["decay"] == 0)]
        right_one.plot(run["pass"], 100 - run["test"], color=color, label=labels[share])
    right_one.set_xlabel("passes over the photos")
    right_one.set_title("Network, new photos wrong, %")
    right_one.legend()
    fig.tight_layout()
    return fig


draw_wrong(strengths, networks)
