# @name The main claims, tested
UNTESTED = ("", "not tested")
clothes_plain = [left("clothes", "plain", n)[1] for n in (1, 2, 3)]
clothes_alone = left("clothes", "EWC", 1)[1]
clothes_three = left("clothes", "EWC", 3)
clothes_fall = after("EWC", 2, "clothes") - after("EWC", 10, "clothes")
best_pairs = pairs[pairs.index.str.startswith("EWC")]["average"].idxmax()
pairs_so_far = pair_runs[pair_runs["method"] == best_pairs].groupby("learned")["right"].mean()
pairs_fall = pairs_so_far[2] - pairs_so_far[5]

MAIN = [
    (
        "Trained plainly on one task after another, a network forgets the old ones",
        "abstract; figure 3A",
        (claims["here"][0], claims["verdict"][0]),
        (
            "on clothes, " + " to ".join(f"{right:.1f}%" for right in clothes_plain),
            word(
                [
                    clothes_plain[1] < clothes_plain[0] - 1,
                    clothes_plain[2] < clothes_plain[1] - 1,
                    clothes_plain[0] - clothes_plain[2] > (97.3 - 87.0) / 2,
                ]
            ),
        ),
    ),
    (
        "A spring of the same strength on every weight does not solve it",
        "section 2.1; figure 3A",
        (
            f"at its best, the worst of three tasks ends {short['equal springs'].min():.1f} points "
            f"short; with EWC, {short['EWC'].min():.1f}",
            claims["verdict"][1],
        ),
        UNTESTED,
    ),
    (
        "With EWC, it learns the new tasks without forgetting the old",
        "abstract; figure 3A",
        (claims["here"][2], claims["verdict"][2]),
        (
            "on clothes, "
            + ", ".join(f"{right:.1f}%" for right in clothes_three)
            + f", where one task alone gets {clothes_alone:.1f}%",
            word(clothes_three > clothes_alone - CLOSE),
        ),
    ),
    (
        "It goes on for many tasks, with only modest growth in errors",
        "section 2.1; figure 3B",
        (
            f"from two tasks to ten, {fall['EWC']:.1f} points; dropout, {fall['dropout']:.1f}",
            word(
                [fall["EWC"] < 2 * paper_fall["EWC"], fall["dropout"] > paper_fall["dropout"] / 2]
            ),
        ),
        (
            f"on clothes, {clothes_fall:.1f} points; digits two at a time, {pairs_fall:.1f} points "
            f"from two tasks to five, ending at {pairs_so_far[5]:.1f}%",
            word([clothes_fall < 2 * paper_fall["EWC"], pairs_fall < 2 * paper_fall["EWC"]]),
        ),
    ),
    (
        "Unlike tasks use their own weights near the input, and share them near the output",
        "section 2.1; figure 3C",
        (
            f"shared: {first['26 x 26']:.2f} in the first layer, {last['26 x 26']:.2f} in the last",
            word(claims["verdict"][6:8] == "holds"),
        ),
        UNTESTED,
    ),
    ("One agent learns ten Atari games in sequence", "abstract; figure 4", UNTESTED, UNTESTED),
]
main_claims = pd.DataFrame(
    [(claim, where, *own, *beyond) for claim, where, own, beyond in MAIN],
    columns=["main claim", "where", "on its own setup", "there", "beyond it", "beyond"],
)
main_claims
