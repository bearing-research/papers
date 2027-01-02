# @name Each way of giving the place, on photos and on text
# @timeout 10800
# The spread of the waves, or without many waves the size of the steps, is chosen on two pictures
# of each kind. What is chosen is scored on six others.
def scores(how, spread, pace, picture):
    said = painted_by(how, spread, picture, pace)
    return [score_of(said[n::2, n::2], picture[n::2, n::2]) for n in (0, 1)], said


rows, chosen_settings, paintings = [], {}, {}
for kind, pictures in all_pictures.items():
    for how, settings in SETTINGS.items():
        guesses = {
            one: np.mean([scores(how, *one, pictures[n])[0][1] for n in TO_CHOOSE])
            for one in settings
        }
        chosen = chosen_settings[kind, how] = max(guesses, key=guesses.get)
        for number in TO_SCORE:
            (shown, between), said = scores(how, *chosen, pictures[number])
            rows.append((kind, how, *chosen, number, shown, between))
            if number == TO_SCORE[0]:
                paintings[kind, how] = said
painted_runs = pd.DataFrame(
    rows,
    columns=[
        "pictures",
        "the network sees",
        "spread",
        "step size",
        "number",
        "points shown",
        "score",
    ],
)
painted_runs.groupby(["pictures", "the network sees"], sort=False)[
    ["spread", "step size", "points shown", "score"]
].mean()
