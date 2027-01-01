# @name By the clock, and by the round
def at_time(name, clock):
    """The best error of each run at these times. Before the first result there is none, and a
    guess is wrong nine times of ten."""
    rows = []
    for best, spent in digit_runs[name]:
        done = np.searchsorted(spent, clock, side="right")
        rows.append(np.append(0.9, best)[done])
    return np.array(rows)


def rounds_to(name, mark, at_once=1):
    """After how many rounds the average best error is this low. The first two tries are a round
    each."""
    there = np.flatnonzero(digit_bests[name].mean(axis=0) <= mark)
    return 2 + int(np.ceil((there[0] - 1) / at_once)) if len(there) else np.inf


def minutes_to(name, mark, at_once=1):
    """After how many minutes the average best error is this low, when so many tries run side by
    side and the next ones wait for the slowest."""
    clock = np.linspace(0, whole, 1000)
    rows = []
    for best, spent in digit_runs[name]:
        each = np.diff(spent, prepend=0)
        # The first two tries come one after the other.
        groups = [[0], [1]] + [range(n, min(n + at_once, TRIES)) for n in range(2, TRIES, at_once)]
        ends = np.cumsum([each[list(group)].max() for group in groups])
        bests = np.append(0.9, [best[group[-1]] for group in groups])
        rows.append(bests[np.searchsorted(ends, clock, side="right")])
    there = np.flatnonzero(np.mean(rows, axis=0) <= mark)
    return clock[there[0]] / 60 if len(there) else np.inf


whole = np.mean([spent[TRIES - 1] for _, spent in digit_runs["GP, averaged"]])
by_then = {
    name: (whole * np.array([0.25, 0.5, 1]), at_time(name, whole * np.array([0.25, 0.5, 1])))
    for name in ("GP, averaged", "GP, per second", "by chance")
}
pd.DataFrame(
    [
        {"way": name}
        | {
            f"after {part} of {whole / 60:.0f} minutes": 100 * found[:, n].mean()
            for n, part in enumerate(("a quarter", "half", "all"))
        }
        for name, (_, found) in by_then.items()
    ]
).round(2)
