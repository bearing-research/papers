# @name The main claims, tested
NOTHING = ("", "not tested")
WHERE = (
    "abstract; section 3; figure 1",
    "abstract; section 4.1",
    "sections 3 and 4; figure 1",
    "section 3",
    "section 5; table 1",
    "section 5; figure 2",
    "section 6",
    "section 5; table 1; figure 2",
)
real_score, average_score = (fooled["score"][n] for n in (1, 2))
least = which.drop(columns="real").min()
BEYOND = {
    0: (
        f"all ten digits: the rarest is {between(least, 1)}% of what is made",
        word([(least >= 5).all()]),
    ),
    4: (
        f"is the score a fair one: real digits get {real_score:.0f}, averages of them "
        f"{average_score:.0f}, made ones {best:.0f}",
        word([real_score > best, real_score > average_score]),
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
