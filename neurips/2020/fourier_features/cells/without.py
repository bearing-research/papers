# @name The same without a network
# @timeout 10800
# Two plain ways to fill in the points between. One is what picture programs do when they enlarge
# a picture: each missing point is a weighted sum of the 16 shown around it. The other adds up the
# waves the network was given, each with one weight, fitted in one go with a penalty on large
# weights ("ridge"). Its spread and its penalty are chosen on the same two pictures. And so that
# looking at few points a step is not what decides, the network paints again with four times as many.
def enlarged(picture):
    """The points shown, and by cubic curves the points half-way between them, edges repeated."""
    shown = np.pad(picture[::2, ::2], ((1, 2), (1, 2), (0, 0)), mode="edge")
    for _ in range(2):
        shown = (9 * (shown[1:-2] + shown[2:-1]) - shown[:-3] - shown[3:]) / 16
        shown = shown.swapaxes(0, 1)
    return np.clip(shown, 0, 1)


def added_up(spread, penalties, truth, asked_of, through_what=None):
    """Scores of plain sums of the same waves, one for each penalty. `asked_of` holds the places
    whose values are wanted, `truth` what is shown."""
    shown, wanted, right = asked_of
    told = np.asarray(seen_as("bell-shaped waves", spread, jnp.float32(shown)), float)
    asked = np.asarray(seen_as("bell-shaped waves", spread, jnp.float32(wanted)), float)
    if through_what is not None:
        told = through_what @ told
    middle = truth.mean(0) if through_what is None else 0.0
    alike, toward = told.T @ told, told.T @ (truth - middle)
    found = []
    for penalty in penalties:
        weights = np.linalg.solve(alike + penalty * np.eye(len(alike)), toward)
        found.append(score_of(np.clip(asked @ weights + middle, 0, 1), right))
    return np.array(found)


PENALTIES = (0.1, 1.0, 10.0, 100.0, 1000.0)
places_shown = np.asarray(grid[::2, ::2]).reshape(-1, 2)
places_between = np.asarray(grid[1::2, 1::2]).reshape(-1, 2)
rows, chosen_sums = [], {}
for kind, pictures in all_pictures.items():

    def summed(number, spread):
        told, right = (pictures[number][n::2, n::2].reshape(-1, 3).astype(float) for n in (0, 1))
        return added_up(spread, PENALTIES, told, (places_shown, places_between, right))

    guesses = {
        spread: np.mean([summed(number, spread) for number in TO_CHOOSE], 0)
        for spread in (1, 2, 3, 4, *SPREADS["bell-shaped waves"])
    }
    spread = max(guesses, key=lambda s: guesses[s].max())
    penalty = int(guesses[spread].argmax())
    chosen_sums[kind] = spread, PENALTIES[penalty]
    settings = chosen_settings[kind, "bell-shaped waves"]
    for number in TO_SCORE:
        between = pictures[number][1::2, 1::2]
        rows.append((kind, "enlarged", number, score_of(enlarged(pictures[number]), between)))
        rows.append((kind, "the waves added up", number, summed(number, spread)[penalty]))
        said = painted_by(
            "bell-shaped waves", settings[0], pictures[number], settings[1], 4 * AT_ONCE
        )
        rows.append(
            (kind, "the network, more points a step", number, score_of(said[1::2, 1::2], between))
        )

matrix = np.asarray(through, float)
places = np.asarray(head_places)


def summed_scan(number, spread):
    flat = heads[number].reshape(-1, 1).astype(float)
    return added_up(
        spread, np.array(PENALTIES) / 1000, matrix @ flat, (places, places, flat), matrix
    )


guesses = {
    spread: np.mean([summed_scan(number, spread) for number in HEADS_TO_CHOOSE], 0)
    for spread in (0.5, 1, *SCAN_SPREADS["bell-shaped waves"])
}
spread = max(guesses, key=lambda s: guesses[s].max())
penalty = int(guesses[spread].argmax())
chosen_sums["heads"] = spread, PENALTIES[penalty] / 1000
for number in HEADS_TO_SCORE:
    rows.append(("heads", "the waves added up", number, summed_scan(number, spread)[penalty]))
print("spread and penalty of the waves added up:", chosen_sums)
without_runs = pd.DataFrame(rows, columns=["pictures", "how", "number", "score"])
without_runs.groupby(["pictures", "how"], sort=False)["score"].mean().to_frame()
