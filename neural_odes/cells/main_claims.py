# @name The main claims, tested
NOTHING = ("", "not tested")
few_steps = short.groupby("looks")["wrong, %"].mean()
its_looks = by_looks.loc[1e-3, "looks there"]
once = wrong["one block six times"]
WHERE = (
    "abstract; section 3; table 1",
    "abstract; sections 2 and 3; table 1",
    "abstract; section 3; figure 3a, b",
    "section 3; figure 3c",
    "section 3; figure 3d",
    "section 4.1; figure 4",
    "section 4.2; figure 5",
    "section 5.1; table 2",
)
BEYOND = {
    0: (
        "a residual network that uses one block six times, with as many weights: "
        f"{once:.2f}% wrong",
        word([wrong["flow"] < once - 0.1]),
    ),
    2: (
        "is the solver still needed after learning, or do even steps with no more looks do as well? "
        f"it is {wrong['flow']:.2f}% wrong with {its_looks:.0f} looks, they are "
        + ", ".join(f"{share:.2f}% with {looks}" for looks, share in few_steps.items()),
        word([(few_steps.loc[:its_looks] > wrong["flow"] + 0.1).all()]),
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
