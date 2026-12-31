# @name The main claims, tested
NOTHING = ("", "not tested")
own = claims["verdict"]
here = claims["here"]


def ratio(way, share):
    """How much happened for each 1 that was said, over the five digits asked about."""
    some = many[(many["taken out"] == way) & np.isclose(many["share, %"], share)]
    return (some["predicted"] * some["actual"]).sum() / (some["predicted"] ** 2).sum()


tenth = {way: ratio(way, 10) for way in ("drawn at random", "the most helpful")}
first = found["the four come first, %"].fillna(0) >= 50
far_ahead = found["times the next"].fillna(0) >= 10
elsewhere = other_table.xs("another", level="mailbox")
at_paper = elsewhere.loc[PAPER_DECAY]

MAIN = [
    (
        "For a softmax classifier, it predicts what learning again without a picture would do",
        "section 4.1; its figure 2",
        (here[0], own[0]),
        (
            "a tenth of the pictures taken out, change for each 1 predicted: "
            + ", ".join(f"{way} {value:.2f}" for way, value in tenth.items()),
            word(0.8 <= value <= 1.25 for value in tenth.values()),
        ),
    ),
    (
        "A quick estimate, which does not even look at every picture, is as good",
        "sections 3 and 4.1; its figure 2",
        (here[1], own[1]),
        NOTHING,
    ),
    (
        "It stays useful for a network that is not convex and has not settled",
        "abstract; section 4.2, its figure 2",
        (here[3], own[3]),
        NOTHING,
    ),
    (
        "It works for losses without a derivative, once they are smoothed",
        "abstract; section 4.3, its figure 3",
        (here[4], own[4]),
        NOTHING,
    ),
    (
        "Being close is not enough: both the loss and the Hessian are needed",
        "section 2.3; its figure 1",
        (here[5], own[5]),
        NOTHING,
    ),
    (
        "It finds the examples behind a mismatch between old and new patients",
        "section 5.3",
        (here[6], own[6]),
        (
            f"other small groups: the four come first in {first.sum()} of {len(found)}, "
            f"10 times ahead in {(first & far_ahead).sum()}",
            word([(first & far_ahead).mean() >= 0.5]),
        ),
    ),
    (
        "It finds wrong labels better than looking at the largest losses",
        "section 5.4; its figure 6",
        (f"found: {here[8]}; new mail right: {here[9]}", word(own[[8, 9]] == "holds")),
        (
            f"another mailbox: found {at_paper['found, % by influence']:.0f} and "
            f"{at_paper['found, % by loss']:.0f}%, new mail right "
            f"{at_paper['right, % by influence']:.1f} against "
            f"{at_paper['right, % by loss']:.1f}%",
            word(
                [
                    at_paper["found, % by influence"] >= at_paper["found, % by loss"] + 5,
                    at_paper["right, % by influence"] > at_paper["right, % by loss"],
                ]
            ),
        ),
    ),
    (
        "It shows how a model works: Inception and an SVM",
        "section 5.1; its figure 4",
        NOTHING,
        NOTHING,
    ),
    (
        "Changes nobody can see to one training picture flip an answer",
        "abstract; section 5.2, its figure 5",
        NOTHING,
        NOTHING,
    ),
]
main_claims = pd.DataFrame(
    [(claim, where, *on, *beyond) for claim, where, on, beyond in MAIN],
    columns=["main claim", "where", "on its own setup", "there", "beyond it", "beyond"],
)
main_claims
