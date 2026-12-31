# @name The main claims, tested
NOTHING = ("", "not tested")
WHERE = (
    "section 3.2; figure 1; table 2",
    "section 3.3; table 1",
    "section 3.4; figure 2",
    "section 3.4; figure 2",
    "section 3.4; figure 2",
    "section 3.5; figure 3",
    "section 3.6; figure 6",
    "sections 3.4 and 3.5",
)
BEYOND = {
    2 + n: (f"clothes: {by_clothes[what][0]}", word(by_clothes[what][1]))
    for n, what in enumerate(("more", "dropout", "pushed", "strangers", "sure"))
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
