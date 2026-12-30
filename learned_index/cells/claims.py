# @name What the paper says, checked
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    if not marks:
        raise ValueError("nothing was checked")
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


SETS = ["longitudes", "edit times", "log-normal"]
FAR = "longitudes, 100 far away"
RECIPE = "log-normal, up to a billion"
apart, together = [
    best[best["lookups"] == lookups].set_index("keys")
    for lookups in ("one at a time", "overlapping")
]


def listed(some, digits=1, unit=""):
    return ", ".join(f"{name} {value:.{digits}f}{unit}" for name, value in some.items())


def times_smaller(some):
    return ", ".join(
        f"{name} {value:.0f} times" if value > 0 else f"{name} none is as fast"
        for name, value in some.items()
    )


def fewer_or_more(some):
    return ", ".join(
        f"{name} {abs(value):.0f}% {'fewer' if value > 0 else 'more'}"
        if abs(value) >= 0.5
        else f"{name} the same"
        for name, value in some.items()
    )


gain, small = apart["learned over B-tree"], apart["times as small as the B-tree"]
hybrid_share, fewer = hybrids["share of the B-tree's time"], hashes["fewer, %"]
saved, wrong = filters["smaller by, %"], filters["learned, wrong on the test, %"]

claims = pd.DataFrame(
    [
        (
            "A learned index finds a key 1.8 to 3.2 times as fast as the best B-tree",
            "one lookup at a time: "
            + listed(gain[SETS], 2)
            + " times; overlapping: "
            + listed(together["learned over B-tree"][SETS], 2),
            word(gain[SETS] >= 1.5),
        ),
        (
            "It can be ten to a hundred times smaller than the B-tree and still be faster",
            "the smallest that is as fast is smaller by: " + times_smaller(small[SETS]),
            word(small[SETS] >= 10),
        ),
        (
            "Where the keys are hard to learn a B-tree takes over, so it is never worse than one",
            "share of the B-tree's time: " + listed(hybrid_share[SETS], 2),
            word([(hybrid_share[SETS] <= 1.1).all()]),
        ),
        (
            "As a hash function, a model leaves 77.5%, 30.0% and 26.7% fewer keys without a slot "
            "of their own",
            "next to a random hash: " + fewer_or_more(fewer[[*SETS, RECIPE]]),
            word(fewer[[*SETS, RECIPE]] >= [38, 15, 13, 13]),
        ),
        (
            "A Bloom filter behind a small network is 36% smaller at 1% false positives, and 15% "
            "at 0.1%",
            f"{saved[1.0]:.0f}% smaller at 1% and {saved[0.1]:.0f}% at 0.1%; false positives on "
            f"other addresses {wrong[1.0]:.2f}% and {wrong[0.1]:.2f}%",
            word(
                [
                    saved[1.0] >= 18 and wrong[1.0] <= 1.2,
                    saved[0.1] >= 7.5 and wrong[0.1] <= 0.12,
                ]
            ),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
