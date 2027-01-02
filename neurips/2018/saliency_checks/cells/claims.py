# @name What the paper says, checked
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    if not marks:
        raise ValueError("nothing was checked")
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


UPPER, EVERY = "and the two before it", "last 4 layers wiped"
NONSENSE = "taught on nonsense"
SIGNS = ("with signs", "without")
big = wiped_runs.groupby(["wiped", "map"])[[*SIGNS, "like edges"]].mean()
small = small_runs.set_index(["pictures", "case", "map"])
SETS = ("digits", "clothes")


def of(pictures, case, how, signs):
    return small.loc[(pictures, case, how), signs]


GUIDED = ("guided backpropagation", "guided GradCAM")
TIMES_PICTURE = ("picture times slope", "integrated gradients")
memorized = taught_runs[taught_runs["labels"] != "true"].set_index("pictures")[
    "right on those taught"
]
edge_means = edge_runs.drop(columns="photo").mean()
at_first = big.loc["nothing", "like edges"]


def listed(hows, number):
    return ", ".join(f"{how} {number(how):.2f}" for how in hows)


claims = pd.DataFrame(
    [
        (
            "The slope and GradCAM change when the network's upper layers are wiped",
            "photos, last layer and three blocks wiped: slope "
            f"{big.loc[(UPPER, 'slope'), 'with signs']:.2f}, GradCAM "
            f"{big.loc[(UPPER, 'GradCAM'), 'with signs']:.2f}; small networks, all wiped: slope "
            + ", ".join(f"{of(s, EVERY, 'slope', 'with signs'):.2f} ({s})" for s in SETS),
            word(
                [
                    big.loc[(UPPER, "slope"), "with signs"] < 0.2,
                    big.loc[(UPPER, "GradCAM"), "with signs"] < 0.5,
                    *(of(s, EVERY, "slope", "with signs") < 0.2 for s in SETS),
                ]
            ),
        ),
        (
            "Guided backpropagation and guided GradCAM hardly notice",
            "how strongly they mark, photos, the same wiping: "
            + listed(GUIDED, lambda how: big.loc[(UPPER, how), "without"])
            + "; clothes, last layer wiped: "
            + listed(GUIDED, lambda how: of("clothes", "last 1 layers wiped", how, "without")),
            word(
                mark >= 0.7
                for how in GUIDED
                for mark in (
                    big.loc[(UPPER, how), "without"],
                    of("clothes", "last 1 layers wiped", how, "without"),
                )
            ),
        ),
        (
            "Maps that end with the picture as a factor keep its look while their signs go",
            "small networks, all wiped, without signs and with: "
            + "; ".join(
                f"{how}, {s} {of(s, EVERY, how, 'without'):.2f} and "
                f"{of(s, EVERY, how, 'with signs'):.2f}"
                for how in TIMES_PICTURE
                for s in SETS
            )
            + "; not counted, photos, last layer and three blocks wiped: "
            + listed(TIMES_PICTURE, lambda how: big.loc[(UPPER, how), "without"]),
            word(
                mark
                for how in TIMES_PICTURE
                for s in SETS
                for mark in (
                    of(s, EVERY, how, "without") >= 0.5,
                    of(s, EVERY, how, "with signs") < 0.2,
                )
            ),
        ),
        (
            "Taught on shuffled labels, the slope's map is another one",
            f"{memorized.min():.0%} or more of the nonsense learned; "
            + "; ".join(
                f"{how}: "
                + ", ".join(f"{of(s, NONSENSE, how, 'with signs'):.2f} ({s})" for s in SETS)
                for how in ("slope", "smoothed slope")
            ),
            word(
                of(s, NONSENSE, how, "with signs") < 0.2
                for how in ("slope", "smoothed slope")
                for s in SETS
            ),
        ),
        (
            "Guided backpropagation still marks the thing drawn when the labels were nonsense",
            "without signs, next to the slope's: "
            + "; ".join(
                f"{s} {of(s, NONSENSE, GUIDED[0], 'without'):.2f} and "
                f"{of(s, NONSENSE, 'slope', 'without'):.2f}"
                for s in SETS
            ),
            word(
                mark
                for s in SETS
                for mark in (
                    of(s, NONSENSE, GUIDED[0], "without") >= 0.5,
                    of(s, NONSENSE, GUIDED[0], "without") > of(s, NONSENSE, "slope", "without"),
                )
            ),
        ),
        (
            "The picture rules any product with it",
            f"clothes times two lots of noise, without signs: {noise_alike[False]:.2f}; only where the "
            f"picture is not black {not_black:.2f}",
            word([noise_alike[False] >= 0.5]),
        ),
        (
            "A single convolution with nothing learned already finds edges",
            "an edge is marked more than a flat place in "
            f"{edge_means['an edge is marked more']:.0%} of pairs, photos",
            word([edge_means["an edge is marked more"] >= 0.8]),
        ),
        (
            "The maps most like an edge detector's are the ones that fail",
            "photos, rank correlation with an edge filter: "
            + listed(at_first.sort_values(ascending=False).index, lambda how: at_first[how]),
            word(
                at_first[failed] > at_first[["slope", "smoothed slope", "GradCAM"]].max()
                for failed in GUIDED
            ),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
