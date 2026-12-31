# @name When the judge stands still
# @timeout 7200
def variety(some):
    """How many kinds of digit there are, counted by how even they are: 10 when all are equally
    many. And how far apart two pictures are, on average, beside two real ones."""
    share = shares(some) / 100
    even = np.exp(-(share * np.log(np.clip(share, 1e-12, 1))).sum())

    def between(x):
        return np.sqrt(((x[:1000] - x[1000:2000]) ** 2).sum(axis=1)).mean()

    return {
        "kinds of digit": even,
        "apart, beside real ones": between(some) / between(new_pictures),
    }


# As many steps for the maker as in the short games, and one for the judge in every twenty. Beside
# it, games that stop after as few steps of the judge, with one of the maker's for each.
BRIEF = SHORT._replace(rounds=SHORT.rounds // 20)
STILL = SHORT._replace(maker_turns=20, rounds=SHORT.rounds // 20)
varieties = pd.DataFrame(
    [
        {"judge learns": how, "start": seed + 1} | variety(some)
        for how, games in (
            ("as often as the maker", [digit_games[game][0][SHORT.rounds] for game in STARTED]),
            (
                "as often, but stops early",
                [play_digits(BRIEF, seed)[0][BRIEF.rounds] for seed in range(3)],
            ),
            ("once in 20 steps", [play_digits(STILL, seed)[0][STILL.rounds] for seed in range(3)]),
        )
        for seed, some in enumerate(games)
    ]
)
varieties.round(2)
