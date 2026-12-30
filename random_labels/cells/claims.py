# @name What the paper says, checked
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


def cell(net, wrong, decay, column="train"):
    return table_1.loc[(net, wrong, decay), column]


def close(net, wrong, decay):
    """Is the training accuracy within a point of the paper's?"""
    return cell(net, wrong, decay) > cell(net, wrong, decay, "paper, train") - 1


NETS = (SMALL, LARGE)
noise = {
    kind: networks[networks["pictures"] == kind].iloc[-1]
    for kind in ("shuffled", "random pixels", "gaussian")
}
random_passes = passes_to(1)
longer = growth["times longer"][1.0]
rising = growth["test error"].is_monotonic_increasing
helps = {net: cell(net, 0, "yes", "test") - cell(net, 0, "no", "test") for net in NETS}
# What the best strength of regularization takes off the kernel's error, in points.
gains = regularized["labels fitted exactly"] - regularized["best strength"]
kernel_errors = exact.set_index("pictures")["wrong on new ones, %"]

claims = pd.DataFrame(
    [
        (
            "Its two plain networks fit random labels: 99.3% and 100% right in training",
            " and ".join(f"{cell(net, 1, 'no'):.1f}%" for net in NETS),
            word(close(net, 1, "no") for net in NETS),
        ),
        (
            "On new photos they are then no better than chance: 10.6% and 10.5% right",
            " and ".join(f"{cell(net, 1, 'no', 'test'):.1f}%" for net in NETS),
            word(cell(net, 1, "no", "test") < 12 for net in NETS),
        ),
        (
            "With the right labels they get 50.5% and 52.4%",
            " and ".join(f"{cell(net, 0, 'no', 'test'):.1f}%" for net in NETS),
            word(
                abs(cell(net, 0, "no", "test") - cell(net, 0, "no", "paper, test")) < 2
                for net in NETS
            ),
        ),
        (
            "Random labels take the small one 1.97 times as long to fit",
            f"{longer:.1f} times, {random_passes} passes against {passes_to(0)}",
            word([longer < 2 * 1.97]),
        ),
        (
            "Noise in place of the pictures is fitted sooner than random labels are",
            f"in {passes_to(0, pictures='gaussian')} passes",
            word(passes_to(0, pictures=kind) < random_passes for kind in noise),
        ),
        (
            "The more labels are random, the more new photos it gets wrong: 49.5% to 89.9%",
            f"{growth['test error'].iloc[0]:.1f}% to {growth['test error'].iloc[-1]:.1f}%, "
            + ("rising at every step" if rising else "but not at every step"),
            word([rising]),
        ),
        (
            "Weight decay changes little on new photos: -0.1 and +1.0 points",
            " and ".join(f"{h:+.1f}" for h in helps.values()),
            word(abs(h) < 2 for h in helps.values()),
        ),
        (
            "With weight decay they still fit random labels: 99.2% and 100%",
            " and ".join(f"{cell(net, 1, 'yes'):.1f}%" for net in NETS),
            word(close(net, 1, "yes") for net in NETS),
        ),
        (
            "A kernel that fits every label gets 1.2% of new digits wrong",
            f"{kernel_errors['digits']:.2f}%",
            word([abs(kernel_errors["digits"] - PAPER_KERNEL["digits"]) < 0.3]),
        ),
        (
            "The same on photos gets 46% wrong",
            f"{kernel_errors['photos']:.1f}%",
            word([abs(kernel_errors["photos"] - PAPER_KERNEL["photos"]) < 3]),
        ),
        (
            "Adding regularization does not improve it on digits",
            f"by {gains['digits', 0]:.2f} points at best, with {FEW:,} digits",
            word([gains["digits", 0] < 0.3]),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
