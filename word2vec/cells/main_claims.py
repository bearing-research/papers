# @name The main claims, tested
NOTHING = ("", "not tested")
WHERE = (
    "abstract; section 3; table 1",
    "section 3; table 1",
    "sections 2.3 and 3; table 1",
    "section 2.3",
    "section 2.2",
    "section 4.1; table 3",
    "section 5; table 5",
    "section 4.1",
)
scores = against.set_index("words from")
by_counting, by_learning = scores["all"]["counting"], scores["all"].drop("counting")
BEYOND = {
    0: (
        f"does counting do as well: {by_counting:.1f}% right, against {between(by_learning)}% by "
        "learning",
        word(by_counting >= by_learning - 3),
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
