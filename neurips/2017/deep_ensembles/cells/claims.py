# @name What the paper says, checked
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    if not marks:
        raise ValueError("nothing was checked")
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


def clearly(way, other):
    """On which tables is the first less surprised than the second, by more than twice the standard
    error over the splits?"""
    wide = runs.pivot(index=["table", "split"], columns="way", values="surprise")
    gap = (wide[other] - wide[way]).groupby("table", sort=False)
    return (gap.mean() > 2 * gap.std() / np.sqrt(gap.count())).loc[list(TABLES)]


def group(rows, way, many, measure):
    """That measure for each group of so many networks."""
    return rows[(rows["way"] == way) & (rows["networks"] == many)][measure].to_numpy()


def ahead(rows, one, other, measure, high=False):
    """Is every group on one side better than every group on the other?"""
    one, other = group(rows, *one, measure), group(rows, *other, measure)
    return one.min() > other.max() if high else one.max() < other.min()


def avg(rows, way, many, measure, digits=3):
    return f"{group(rows, way, many, measure).mean():.{digits}f}"


THREE = ("wrong", "surprise", "Brier")
DROPPED = ("dropout 0.1", "dropout 0.5")


def on_pictures(rows):
    """The five claims about pictures: what was found, and one mark for each thing looked at."""
    best = min(DROPPED, key=lambda way: group(rows, way, 10, "surprise").mean())
    return {
        "more": (
            f"{avg(rows, 'plain', 1, 'wrong', 2)}% wrong with one, "
            f"{avg(rows, 'plain', 10, 'wrong', 2)}% with ten; surprise "
            f"{avg(rows, 'plain', 1, 'surprise')} and {avg(rows, 'plain', 10, 'surprise')}",
            [ahead(rows, ("plain", 10), ("plain", 1), m) for m in THREE],
        ),
        "dropout": (
            f"surprise {avg(rows, 'plain', 5, 'surprise')} with five networks, "
            f"{avg(rows, best, 5, 'surprise')} with five passes; "
            f"{avg(rows, 'plain', 5, 'wrong', 2)} and {avg(rows, best, 5, 'wrong', 2)}% wrong",
            [
                all(ahead(rows, ("plain", many), (way, many), m) for way in DROPPED)
                for m in THREE
                for many in (5, 10)
            ],
        ),
        "pushed": (
            "surprise of five: "
            + ", ".join(
                f"{avg(rows, way, 5, 'surprise')} {name}"
                for way, name in (
                    ("plain", "as they come"),
                    ("noise", "with noise"),
                    ("pushed", "with the worst push"),
                )
            ),
            [ahead(rows, ("pushed", 5), (way, 5), "surprise") for way in ("plain", "noise")],
        ),
        "strangers": (
            "unsure "
            + ", ".join(avg(rows, "plain", many, "unsure of strangers", 2) for many in MANY)
            + f" with 1, 5 and 10 networks, {avg(rows, best, 10, 'unsure of strangers', 2)} with "
            "ten passes",
            [
                ahead(rows, ("plain", 5), ("plain", 1), "unsure of strangers", True),
                ahead(rows, ("plain", 10), ("plain", 5), "unsure of strangers", True),
                *(
                    ahead(rows, ("plain", 10), (w, 10), "unsure of strangers", True)
                    for w in DROPPED
                ),
            ],
        ),
        "sure": (
            f"right on {avg(rows, 'plain', 10, 'right when sure', 1)}% when sure, "
            f"{avg(rows, best, 10, 'right when sure', 1)}% with dropout",
            [
                group(rows, "plain", 10, "right when sure").mean()
                >= group(rows, way, 10, "right when sure").mean() + 5
                for way in DROPPED
            ],
        ),
    }


by_digits, by_clothes = on_pictures(digit_groups), on_pictures(clothes_groups)
better, worse = clearly("log score", "dropout"), clearly("dropout", "log score")
spread_helps = clearly("log score", "squares")
claims = pd.DataFrame(
    [
        (
            "A network should learn how unsure it is, not have it read off how others differ",
            f"clearly less surprised on {spread_helps.sum()} of {len(TABLES)} tables",
            word(spread_helps),
        ),
        (
            "On tables of numbers, five networks are as good as dropout or better",
            f"clearly better on {better.sum()} of {len(TABLES)} tables, clearly worse on "
            f"{worse.sum()}",
            word([not worse.any(), better.sum() >= len(TABLES) / 2]),
        ),
        ("More networks make fewer mistakes, and are less surprised", *by_digits["more"]),
        ("They are much better than dropout with as many passes", *by_digits["dropout"]),
        ("Pictures pushed the worst way help, more than noise does", *by_digits["pushed"]),
        (
            "They are less sure about strangers, the more so with more networks",
            *by_digits["strangers"],
        ),
        ("Where they are sure, they can be trusted more than dropout", *by_digits["sure"]),
        ("It works on street numbers and on ImageNet too", "", "not tested"),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims["verdict"] = [v if isinstance(v, str) else word(v) for v in claims["verdict"]]
claims
