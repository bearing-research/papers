# @name The main claims, tested
UNTESTED = ("", "not tested")
verdict = claims["verdict"]
stopped = stopping.set_index("labels made random")
early = stopped["at best"] - stopped["at the end"]
halfway = regularized.xs(0.4, level="wrong")

MAIN = [
    (
        "Networks fit random labels perfectly, and are then at chance on new pictures",
        "abstract; table 1",
        (
            f"its two plain networks: {claims['here'][0]} in training, {claims['here'][1]} on new "
            "photos",
            word(v == "holds" for v in verdict[[0, 1]]),
        ),
        UNTESTED,
    ),
    (
        "So do state-of-the-art convolutional networks, up to ImageNet",
        "abstract; tables 1 and 2",
        UNTESTED,
        UNTESTED,
    ),
    (
        "Convolutional networks fit pictures replaced by noise as well",
        "abstract; figure 1a",
        UNTESTED,
        (
            "with a plain network, "
            + ", ".join(f"{kind} {end['train']:.1f}%" for kind, end in noise.items()),
            word(end["train"] >= 99 for end in noise.values()),
        ),
    ),
    (
        "Random labels take only a small constant factor longer to fit",
        "section 1.1; figure 1b",
        (claims["here"][3], verdict[3]),
        UNTESTED,
    ),
    (
        "New pictures go wrong steadily more often as more labels are random",
        "section 1.1; figure 1c",
        (claims["here"][5], verdict[5]),
        UNTESTED,
    ),
    (
        "Explicit regularization is neither necessary nor enough to control the error",
        "section 1.1; tables 1 and 4",
        (
            f"weight decay adds {claims['here'][6]} points, and random labels still fit",
            word(v == "holds" for v in verdict[[6, 7]]),
        ),
        (
            f"with 40% of the labels random, stopping early gains {early[0.4]:.1f} points; "
            f"with right ones, {early[0]:.1f}",
            word([early[0.4] < 2]),
        ),
    ),
    (
        "A kernel that fits every label exactly does well; on digits, regularization does not help",
        "section 5; table 3",
        (
            f"{claims['here'][8]} of digits and {claims['here'][9]} of photos wrong; "
            f"regularization gains {gains['digits', 0]:.2f} points on {FEW:,} digits",
            word(v == "holds" for v in verdict[[8, 9, 10]]),
        ),
        (
            f"with 40% of the labels of {FEW:,} pictures random, it takes the error from "
            + " and from ".join(
                f"{row['labels fitted exactly']:.1f}% to {row['best strength']:.1f}% on {name}"
                for name, row in halfway.iterrows()
            ),
            word(gains.xs(0.4, level="wrong") < 1),
        ),
    ),
]
main_claims = pd.DataFrame(
    [(claim, where, *own, *beyond) for claim, where, own, beyond in MAIN],
    columns=["main claim", "where", "on its own setup", "there", "beyond it", "beyond"],
)
main_claims
