# @name The main claims, tested
NOTHING = ("", "not tested")
WHERE = (
    "abstract; section 3; figures 2 and 4",
    "abstract; section 3; figures 2 and 4",
    "section 3; figure 4",
    "section 4; figure 6",
    "section 4; figure 6",
    "section 5.2",
    "section 5.3; figure 7",
    "section 1; figure 1",
)
covered = blank_runs.groupby("painted over by")["share after"].mean()
at_upper = big.loc[UPPER]
BEYOND = {
    0: (
        "is the verdict the same with signs and without? photos: "
        + "; ".join(
            f"{how} {at_upper.loc[how, SIGNS[0]]:.2f} and {at_upper.loc[how, SIGNS[1]]:.2f}"
            for how in ("slope", "GradCAM", *GUIDED)
        ),
        word(
            [
                at_upper.loc["slope", "without"] < 0.2,
                at_upper.loc["GradCAM", "without"] < 0.5,
                *(at_upper.loc[how, "with signs"] >= 0.7 for how in GUIDED),
            ]
        ),
    ),
    1: (
        "then it should find what matters less well than the slope does. Share left to the answer "
        f"after painting over a tenth of the photo: guided {covered[GUIDED[0]]:.2f}, slope "
        f"{covered['slope']:.2f}, chance {covered['chance']:.2f}",
        word([covered[GUIDED[0]] >= covered["slope"] + 0.02]),
    ),
    6: (
        "is it marked differently, which is what the paper reasons? the map varies more around an edge "
        f"than around a flat place in {edge_means['an edge is marked less evenly']:.0%} of pairs",
        word([edge_means["an edge is marked less evenly"] >= 0.8]),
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
