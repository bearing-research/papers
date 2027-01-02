# @name The same searches in the paper's tables
# @timeout 7200
GRID_TRIES = {"topics": 50, "motifs": 100}
# As in the paper, but for its parallel searches.
GRID_WAYS = {
    "topics": {
        "GP, averaged": WAYS["GP, averaged"],
        "GP, best guess": WAYS["GP, best guess"],
        "GP, per second": Way(per_second=True),
    },
    "motifs": {
        "GP, averaged": WAYS["GP, averaged"],
        "GP, squared exponential": Way(kernel="squared exponential"),
        "GP, per second": Way(per_second=True),
    },
}


def look_in(table):
    """A try is a row of this table."""
    known = {tuple(row[:3]): tuple(row[3:]) for row in table.to_numpy()}
    return lambda one: known[tuple(one)]


def after_days(found, days):
    """The average best result once this much time was spent."""
    at = [max(1, np.searchsorted(spent, days * 86400, side="right")) for _, spent in found]
    return np.mean([best[n - 1] for n, (best, _) in zip(at, found, strict=True)])


grid_runs = {}
for problem, table in paper_grids.items():
    spots, tries = table[["a", "b", "c"]].to_numpy(), GRID_TRIES[problem]
    grid_runs[problem] = many(GRID_WAYS[problem], 100, look_in(table), tries, 3, spots)
    chance = {"by chance": WAYS["by chance"]}
    grid_runs[problem] |= many(chance, 100, look_in(table), 2 * tries, 3, spots)
# A quarter of the time that the paper's way takes for all its tries.
quarter = {
    problem: np.mean([spent[-1] for _, spent in runs["GP, averaged"]]) / 4 / 86400
    for problem, runs in grid_runs.items()
}
pd.DataFrame(
    [
        {"problem": problem, "way": name}
        | {f"after {n} tries": np.mean([best[n - 1] for best, _ in found]) for n in (10, 20, 50)}
        | {
            "found the best by 50": np.mean([best[49] <= low for best, _ in found]),
            "days": quarter[problem],
            "after these days": after_days(found, quarter[problem]),
        }
        for problem, runs in grid_runs.items()
        for low in [paper_grids[problem]["result"].min()]
        for name, found in runs.items()
    ]
).round(4)
