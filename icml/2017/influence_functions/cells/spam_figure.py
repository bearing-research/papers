# @name Labels put right, mail by mail
import matplotlib.pyplot as plt

plt.style.use("strata")
COLORS = {"influence": "C0", "loss": "C1", "at random": "C2"}


def draw_repairs(rows):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    start = rows[rows["way"] == "none"]["right, %"].mean()
    for way, color in COLORS.items():
        mean = rows[rows["way"] == way].groupby("checked, %")[["found, %", "right, %"]].mean()
        left.plot([0, *mean.index], [0, *mean["found, %"]], color=color, marker="o", label=way)
        right.plot([0, *mean.index], [start, *mean["right, %"]], color=color, marker="o", label=way)
    left.set_title("Wrong labels found, %")
    right.set_title("New mail told right, %")
    for ax in (left, right):
        ax.set_xlabel("mail checked, %")
        ax.legend()
    fig.tight_layout()
    return fig


draw_repairs(repairs)
