# @name The main claims, tested
NOTHING = ("", "not tested")
WHERE = (
    "abstract; section 4.1; table 1",
    "section 4.1; table 1",
    "section 4.1; table 1",
    "section 4.1; table 1",
    "section 3; figure 2",
    "section 4.3; table 3",
    "section 4.2; table 2",
    "section 4.1; table 1",
)
broad = kinds.loc["ball", "the more nouns below, the nearer the middle"]
BEYOND = {
    0: (
        "with flat space let free of its bounds: "
        + side_by_side(maps, "ball", "flat, free", (5, 10, 50)),
        word(maps["ball", n] >= maps["flat, free", n] + 0.02 for n in (5, 10, 50)),
    ),
    1: (
        "with flat space let free of its bounds, mammals: "
        f"{small_maps['ball', 5]:.3f} and {small_maps['flat, free', 200]:.3f}",
        word([small_maps["ball", 5] > small_maps["flat, free", 200]]),
    ),
    4: (
        "of the nouns with others below them, do those with more lie nearer the middle? "
        f"rank correlation {broad:.2f}",
        word([broad >= 0.5]),
    ),
    7: (
        f"on the mammals, learned to the end: {side_by_side(small_maps, 'ball', 'flat with a shift')}",
        word(small_maps["ball", n] > small_maps["flat with a shift", n] for n in FEW),
    ),
}
main_claims = pd.DataFrame(
    [
        (says, where, here, there, *BEYOND.get(n, NOTHING))
        for n, ((says, here, there), where) in enumerate(
            zip(claims.itertuples(index=False), WHERE, strict=True)
        )
    ],
    columns=["main claim", "where", "on its own setup", "there", "beyond it", "beyond"],
)
main_claims
