# @name The main claims, scored
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


UNTESTED = ("", "not tested")
later = today[today["year"] > 2017].set_index("network")
old = [raw[n] for n in ece.index if "LeNet" in n]
off = raw.drop([n for n in ece.index if "LeNet" in n])
halved, later_halved = cooled < raw / 2, later["ece_temperature"] < later["ece"] / 2
curve_wins = later["ece_curve"] < later["ece_temperature"]
MAIN = [
    (
        "Modern networks are poorly calibrated, and those of a decade before were not",
        "abstract; table 1",
        (
            f"off by over 4% on {(off > 4).sum()} of {len(off)}; the old LeNets by {min(old):.0f} and {max(old):.0f}%",
            word([(off > 4).mean() > 0.5, max(old) < 5]),
        ),
        (
            f"off by over 4% on {(later['ece'] > 4).sum()} of {len(later)} networks from 2020 on",
            word(later["ece"] > 4),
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
            f"it more than halves the error on {halved.sum()} of {len(halved)} networks",
            word([halved.mean() > 0.5]),
        ),
        (
            f"it more than halves it on {later_halved.sum()} of {len(later)} networks from 2020 on",
            word(later_halved),
        ),
    ),
    (
        "It is often the most effective fix",
        "section 6",
        (
            f"clearly better {wins.sum()} times of {len(contest)}, clearly worse {losses.sum()}",
            word([wins.sum() > losses.sum()]),
        ),
        (
            f"a fix the paper did not try, a rising curve, does better on {curve_wins.sum()} of {len(later)}",
            word(~curve_wins),
        ),
    ),
    ("The same is true of documents, not only images", "abstract; table 1", UNTESTED, UNTESTED),
]
main_claims = pd.DataFrame(
    [(claim, where, *own, *beyond) for claim, where, own, beyond in MAIN],
    columns=["main claim", "where", "on its own setup", "there", "beyond it", "beyond"],
)
main_claims
