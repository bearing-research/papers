# @name The main claims, tested
NOTHING = ("", "not tested")
WHERE = (
    "sections 3 and 4",
    "abstract; section 5; its table 1",
    "abstract; section 5; its table 1",
    "section 1",
    "section 5; its table 1",
    "section 5; its figure 3",
    "section 5; its figure 3",
)
lost = today["best random features, all rows"] - today["boosted trees, all rows"]
BEYOND = {
    1: (
        f"behind today's boosted trees by {listed(lost, 2)} points on {FOUR}",
        word(lost <= 1),
    )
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
