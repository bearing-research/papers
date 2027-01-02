# @name The main claims, tested
NOTHING = ("", "not tested")
WHERE = (
    "abstract; section 5.2; figure 4",
    "section 5.2; figure 4",
    "section 5.2; figure 4",
    "section 5.3; table 2",
    "section 5.3; table 2",
    "section 5.3; table 4",
    "abstract; sections 5.2 and 5.4",
)
few_words = shoppers.loc["few lines of code"]
best = il if il["right"] > rl["right"] else rl
BEYOND = {
    0: (
        f"against a rule of a few lines that also reads the choices: {pair(best)}, against "
        f"{pair(few_words)}",
        word([best["score"] > few_words["score"], best["right"] > few_words["right"]]),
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
