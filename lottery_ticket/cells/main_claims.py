# @name The main claims, tested
NOTHING = ("", "not tested")
own = claims["verdict"]
signs = by_size.loc["only the signs"]
won = runs[runs["network"] == "winning ticket"]
signed = runs[runs["network"] == "only the signs"]
over_signs = {
    number: gap(won[won["round"] == number], signed[signed["round"] == number], "test at best")
    for number in (9, 15)
}
clock = by_clock["digits"]

MAIN = [
    (
        "Trained alone from their first weights, much smaller networks inside a network match "
        "its accuracy in no more steps",
        "section 2; its figure 4",
        (claims["here"][0], own[0]),
        (
            f"clothes: best step {clothes.loc[7, 'best step']:,.0f} and "
            f"{clothes.loc[9, 'best step']:,.0f}, whole {clothes.loc[0, 'best step']:,.0f}; right "
            f"{clothes.loc[7, 'test at best']:.2f} and {clothes.loc[9, 'test at best']:.2f}%, "
            f"whole {clothes.loc[0, 'test at best']:.2f}%",
            word(matches(clothes, [7, 9])),
        ),
    ),
    (
        "They learn faster than the whole network and become more accurate",
        "section 2; its figures 3 and 4",
        (claims["here"][1], own[1]),
        (
            f"steps to reach what the whole network has at its best: {clock[0]:,.0f}, at 21% "
            f"{clock[7]:,.0f}, at 13.5% {clock[9]:,.0f}",
            word([clock[7] < clock[0], clock[9] < clock[0]]),
        ),
    ),
    (
        "Their first weights matter: with new ones they learn slower and worse",
        "section 2; its figure 4",
        (claims["here"][2], own[2]),
        (
            "against keeping only the sign of each first weight: "
            + ", ".join(
                f"{over_signs[number][0]:+.2f} points at {size} (standard error "
                f"{over_signs[number][1]:.2f})"
                for number, size in ((9, "13.5%"), (15, "3.6%"))
            ),
            word(mean > 2 * error for mean, error in over_signs.values()),
        ),
    ),
    (
        "Small networks with random places learn slower and worse the smaller they are",
        "section 1; its figure 1",
        (claims["here"][3], own[3]),
        NOTHING,
    ),
    (
        "Pruning over many rounds finds smaller winning tickets than pruning once",
        "section 2; its figure 4",
        (claims["here"][4], own[4]),
        NOTHING,
    ),
    (
        "Winning tickets generalize better",
        "section 2; its figure 4",
        (claims["here"][5], own[5]),
        (
            f"clothes: {higher(clothes, 7, 'test at end'):+.2f} points at 21%, "
            f"{higher(clothes, 9, 'test at end'):+.2f} at 13.5%",
            word(higher(clothes, number, "test at end") > 0 for number in (7, 9)),
        ),
    ),
    ("The same holds for convolutional networks", "section 3; its figure 5", NOTHING, NOTHING),
    (
        "Deeper networks need a slow start of the learning rate for tickets to be found",
        "section 4; its figures 7 and 8",
        NOTHING,
        NOTHING,
    ),
]
main_claims = pd.DataFrame(
    [(claim, where, *here, *beyond) for claim, where, here, beyond in MAIN],
    columns=["main claim", "where", "on its own setup", "there", "beyond it", "beyond"],
)
main_claims
