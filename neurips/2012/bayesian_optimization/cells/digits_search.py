# @name The same searches for the digits' settings
# @timeout 7200
TRIES, RUNS = 60, 60
places = np.stack(
    np.meshgrid(*(np.linspace(0, 1, count) for count in SIZES), indexing="ij"), axis=-1
).reshape(-1, 4)


def look_up(one):
    """A try is a place in the grid, whose result is known."""
    at = tuple(np.rint(one * (np.array(SIZES) - 1)).astype(int))
    return wrong[at], seconds[at]


SHORT = {
    "GP, best guess": WAYS["GP, best guess"],
    "tree-Parzen": WAYS["tree-Parzen"],
    "GP, squared exponential": Way(kernel="squared exponential"),
    "GP, three at once": Way(at_once=3),
}
# These three are compared by the clock too, and need enough tries to fill the time.
LONG = {
    "GP, averaged": WAYS["GP, averaged"],
    "GP, per second": Way(per_second=True),
    "by chance": WAYS["by chance"],
}
digit_runs = many(LONG, RUNS, look_up, 2 * TRIES, 4, places)
digit_runs |= many(SHORT, RUNS, look_up, TRIES, 4, places)
# Twice as many tries by chance, as with two machines in place of one.
twice = {
    "Branin-Hoo": many({"by chance": Way(other="by chance")}, 100, branin, 100, 2)["by chance"],
    "digits": many({"by chance": Way(other="by chance")}, 100, look_up, 2 * TRIES, 4, places)[
        "by chance"
    ],
}
digit_bests = {
    name: np.array([best[:TRIES] for best, _ in found]) for name, found in digit_runs.items()
}
pd.DataFrame(
    [
        {"way": name}
        | {f"after {n} tries": 100 * best[:, n - 1].mean() for n in (5, 10, 20, 30, 60)}
        for name, best in digit_bests.items()
    ]
).round(2)
