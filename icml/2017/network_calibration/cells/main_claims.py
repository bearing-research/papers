# @name The main claims, tested
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


def most(marks):
    """For a claim about most of them: more than half holds, and fewer holds in part."""
    share = marks.mean()
    return "holds" if share > 0.5 else "in part" if share > 0 else "does not hold"


UNTESTED = ("", "not tested")
later = today[today["year"] > 2017].set_index("network")
# The twelve networks above, and the two on ImageNet that the paper has too.
theirs = today.dropna(subset="paper_ece").assign(network=lambda t: "ImageNet, " + t["network"])
theirs = theirs.set_index("network")
trained_here = pd.concat([raw, theirs["ece"]])
cooled_here = pd.concat([cooled, theirs["ece_temperature"]])
lenet = trained_here.index.str.contains("LeNet")
old, off = trained_here[lenet], trained_here[~lenet] > 4
halved, later_halved = cooled_here < trained_here / 2, later["ece_temperature"] < later["ece"] / 2
by_data_set = halved.groupby(halved.index.str.split(",").str[0]).mean() > 0.5
# How many networks each fix leaves with the lowest error of the six.
lowest = ece.drop(columns="Uncalibrated").idxmin(axis=1).value_counts()
runner_up = lowest.drop("Temp. scaling").max()
curve_wins = later["ece_curve"] < later["ece_temperature"]
MAIN = [
    (
        "Modern networks are poorly calibrated, and those of a decade before were not",
        "abstract; table 1",
        (
            f"off by over 4% on {off.sum()} of {len(off)}; the old LeNets by {old.min():.0f} and {old.max():.0f}%",
            word([off.mean() > 0.5, old.max() < 5]),
        ),
        (
            f"off by over 4% on {(later['ece'] > 4).sum()} of {len(later)} networks from 2020 on",
            most(later["ece"] > 4),
        ),
    ),
    (
        "Depth, width, weight decay and batch normalization matter to it",
        "abstract; section 3",
        UNTESTED,
        UNTESTED,
    ),
    (
        "On most data sets, one temperature is enough to calibrate a network",
        "abstract; table 1",
        (
            f"it more than halves the error of most networks on {by_data_set.sum()} of {len(by_data_set)} data sets",
            most(by_data_set),
        ),
        (
            f"it more than halves it on {later_halved.sum()} of {len(later)} networks from 2020 on",
            most(later_halved),
        ),
    ),
    (
        "It is often the most effective fix",
        "section 6",
        (
            f"it leaves the lowest error on {lowest['Temp. scaling']} of {len(ece)} networks, no other fix on more than {runner_up}",
            word([lowest["Temp. scaling"] > runner_up]),
        ),
        (
            f"a fix the paper did not try, a rising curve, does better on {curve_wins.sum()} of {len(later)}",
            most(~curve_wins),
        ),
    ),
    ("The same is true of documents, not only images", "abstract; table 1", UNTESTED, UNTESTED),
]
main_claims = pd.DataFrame(
    [(claim, where, *own, *beyond) for claim, where, own, beyond in MAIN],
    columns=["main claim", "where", "on its own setup", "there", "beyond it", "beyond"],
)
main_claims
