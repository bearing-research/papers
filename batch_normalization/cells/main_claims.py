# @name The main claims, tested
def seen(bend, normed, times=None, steps=LONG):
    """The runs on photos with this bend, normalized or not, at so many times the plain rate."""
    return [
        one
        for one in shown
        if (one["bend"], one["normalized"], one["steps"]) == (bend, normed, steps)
        and (times is None or np.isclose(one["rate"], times * plain_rate))
    ]


def best_of(some):
    return max(some, key=lambda one: one["held back"][-1])


def reaches(one, mark):
    """The first step at which a run gets so many of the photos held back right."""
    there = np.flatnonzero(one["held back"] >= mark)
    return one["steps"] / 40 * (there[0] + 1) if len(there) else np.inf


plain_photos = best_of(seen("ReLU", False))
mark = plain_photos["held back"].max()
same_rate = reaches(seen("ReLU", True, 1)[0], mark)
in_a_hurry = [reaches(one, mark) for t in (5, 30) for one in seen("ReLU", True, t, SHORT)]
in_a_hurry += [reaches(one, mark) for t in (5, 30) for one in seen("ReLU", True, t)]
best_photos = best_of(seen("ReLU", True))
bent, bent_plain = best_of(seen("sigmoid", True)), best_of(seen("sigmoid", False))
own_gap = gap("normalized, its own best", "plain")
slow_plain, calm, shaken = (row for _, row in at_a_tenth.iterrows())
helped = few.groupby(["normalized", "dropout"])[["held back", "new digits"]].mean()
with_drop = {
    n: helped.loc[n].drop(index=0.0).sort_values("held back")["new digits"].iloc[-1]
    for n in (False, True)
}
alone = helped.loc[(True, 0.0), "new digits"]
NOTHING = ("", "not tested")


def own(number):
    return claims["here"][number], claims["verdict"][number]


def about(steps):
    return f"{steps:,.0f}" if np.isfinite(steps) else "never"


MAIN = [
    (
        claims["the paper says"][0],
        "abstract; section 4.1; figure 1a",
        own(0),
        (
            f"with the best rate and first weights for each {ends('normalized, its own best'):.2f} "
            f"and {ends('plain'):.2f}%, {own_gap[0]:+.2f} points (standard error {own_gap[1]:.2f})",
            word([own_gap[0] > 2 * own_gap[1]]),
        ),
    ),
    (
        "The inputs of its sigmoids stay much steadier, and that is why it learns faster",
        "sections 2 and 4.1; figure 1b, c",
        own(1),
        (
            f"at a tenth of the rate it is faster, 95% after {calm['steps to 95%']:,.0f} steps, plain "
            f"{slow_plain['steps to 95%']:,.0f}; with noise put back in, its middle moves "
            f"{shaken['middle moves']:.1f}, plain {slow_plain['middle moves']:.1f}, and it takes "
            f"{shaken['steps to 95%']:,.0f}",
            word([shaken["steps to 95%"] > slow_plain["steps to 95%"]]),
        ),
    ),
    (claims["the paper says"][2], "abstract; section 3.3", own(2), NOTHING),
    (claims["the paper says"][3], "abstract; section 3.3", own(3), NOTHING),
    (
        "Deep networks learn with sigmoids, which they do not without it",
        "abstract; section 4.2.2",
        NOTHING,
        (
            f"small photos: {bent['right']:.0f}% right, plain {bent_plain['right']:.0f}%, and plain "
            f"with ReLU {plain_photos['right']:.0f}%",
            word(
                [
                    all(one["right"] < 15 for one in seen("sigmoid", False)),
                    bent["right"] >= plain_photos["right"] - 10,
                ]
            ),
        ),
    ),
    (
        "On ImageNet it gets as far in 14 times fewer steps, and then further",
        "abstract; section 4.2; figures 2 and 3",
        NOTHING,
        (
            f"small photos: as good as the plain one ever gets, {mark:.1f}%, after "
            f"{about(same_rate)} steps at the same rate and {about(min(in_a_hurry))} at a higher "
            f"one, plain {about(reaches(plain_photos, mark))}; at the end {best_photos['right']:.1f}"
            f" and {plain_photos['right']:.1f}%",
            word(
                [
                    same_rate < reaches(plain_photos, mark) / 2,
                    min(in_a_hurry) <= reaches(plain_photos, mark) / 5,
                    best_photos["right"] > plain_photos["right"] + 1,
                ]
            ),
        ),
    ),
    (
        "It regularizes, so that dropout can go",
        "abstract; sections 3.4 and 4.2.1",
        NOTHING,
        (
            f"learning from 5,000 digits: {alone:.2f}% right without dropout and "
            f"{with_drop[True]:.2f} with it, plain with dropout {with_drop[False]:.2f}%",
            word([alone >= with_drop[False], alone >= with_drop[True] - 0.1]),
        ),
    ),
    ("Six such networks set a record on ImageNet", "section 4.2.3; figure 4", NOTHING, NOTHING),
]
main_claims = pd.DataFrame(
    [(claim, where, *here, *beyond) for claim, where, here, beyond in MAIN],
    columns=["main claim", "where", "on its own setup", "there", "beyond it", "beyond"],
)
main_claims
