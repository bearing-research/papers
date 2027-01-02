# @name How do they score?
scores = pd.DataFrame(
    [
        {"game": game, "rounds": rounds} | window_score(made)
        for game, (by_rounds, _) in digit_games.items()
        for rounds, made in by_rounds.items()
    ]
)
early = pd.DataFrame(
    [
        {"game": game} | dict(zip(GOALS, digit_games[game][1][:1000].mean(axis=0), strict=True))
        for game in STARTED
    ]
)
scores.round(2)
