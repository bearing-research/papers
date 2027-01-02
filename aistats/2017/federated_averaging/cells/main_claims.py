# @name The main claims, tested
NOTHING = ("", "not tested")
WHERE = (
    "section 2; figure 1",
    "abstract; table 4",
    "abstract; section 3; table 4",
    "section 3; tables 2 and 4",
    "section 3; table 1",
    "section 3; figure 2",
    "section 3; figure 3",
    "section 3; table 2",
)


def next_to_push(how):
    """Against one step a round with a push: what it says, and whether averaging still needs at
    most half as many rounds."""
    rounds, best = pushed[how][0], needed[how].min()
    return f"{rounds:.0f} rounds, averaging {best:.0f} at best", word([best <= rounds / 2])


BEYOND = {}
for n, how in ((1, "mixed"), (2, "split")):
    says, verdict = next_to_push(how)
    BEYOND[n] = f"one step a round, and a server that keeps going: {says}", verdict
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
