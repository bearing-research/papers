# @name What the paper says, checked
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    if not marks:
        raise ValueError("nothing was checked")
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


def lead(bests, better, other):
    """How much lower the best so far is, on average over a run, and the standard error."""
    a, b = bests[better].mean(axis=1), bests[other].mean(axis=1)
    return b.mean() - a.mean(), (a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)) ** 0.5


def first_below(bests, name, mark):
    there = np.flatnonzero(bests[name].mean(axis=0) <= mark)
    return there[0] + 1 if len(there) else np.inf


def tries_in_words(count):
    return f"{count:,.0f}" if np.isfinite(count) else "more than it had"


hill_lead = lead(hill_bests, "GP, averaged", "GP, best guess")
digit_lead = lead(digit_bests, "GP, averaged", "GP, best guess")
LOWEST = 0.397887
hill_tries = {n: first_below(hill_bests, n, LOWEST + 0.5) for n in WAYS}
tree_end = digit_bests["tree-Parzen"].mean(axis=0)[-1]
digit_tries = {n: first_below(digit_bests, n, tree_end) for n in WAYS}
clock_lead = by_then["GP, averaged"][1].mean(axis=0) - by_then["GP, per second"][1].mean(axis=0)
single_end = digit_bests["GP, averaged"].mean(axis=0)[TRIES // 2 - 1]
motif_bests = {
    name: np.array([best[:100] for best, _ in found]) for name, found in grid_runs["motifs"].items()
}
motif_lead = lead(motif_bests, "GP, averaged", "GP, squared exponential")
topic_runs = grid_runs["topics"]
topic_best = paper_grids["topics"]["result"].min()
there_by_50 = np.mean([best[49] <= topic_best for best, _ in topic_runs["GP, averaged"]])
topic_end = np.mean([best[49] for best, _ in topic_runs["GP, averaged"]])
topic_chance = np.mean([best[99] for best, _ in topic_runs["by chance"]])
rounds = [rounds_to("GP, averaged", single_end), rounds_to("GP, three at once", single_end, 3)]
minutes = [minutes_to("GP, averaged", single_end), minutes_to("GP, three at once", single_end, 3)]
claims = pd.DataFrame(
    [
        (
            "Averaging over the belief's own settings beats one best guess of them",
            f"the best so far is lower by {hill_lead[0]:.2f} (standard error {hill_lead[1]:.2f}) on "
            f"Branin-Hoo and by {100 * digit_lead[0]:.2f} points ({100 * digit_lead[1]:.2f}) on "
            "digits",
            word(gap > 2 * error for gap, error in (hill_lead, digit_lead)),
        ),
        (
            "It finds the lowest point of Branin-Hoo in less than half the tries of the "
            "tree-Parzen method",
            f"within 0.5 of it after {tries_in_words(hill_tries['GP, averaged'])} tries, against "
            f"{tries_in_words(hill_tries['tree-Parzen'])}",
            word([hill_tries["GP, averaged"] <= hill_tries["tree-Parzen"] / 2]),
        ),
        (
            "And so for the settings of a model that reads digits",
            f"as low as the other after {TRIES} tries ({100 * tree_end:.2f}% wrong) after "
            f"{tries_in_words(digit_tries['GP, averaged'])}",
            word([digit_tries["GP, averaged"] <= TRIES / 2]),
        ),
        (
            "Counting the seconds a try takes finds good settings sooner",
            "error lower by "
            + " and ".join(f"{100 * gap:.2f}" for gap in clock_lead[:2])
            + f" points after a quarter and half of {whole / 60:.0f} minutes",
            word(gap > 0 for gap in clock_lead[:2]),
        ),
        (
            "Several tries at once save time and lose little",
            f"three at once are as good after {rounds[1]} rounds as one at a time after "
            f"{rounds[0]}, and after {minutes[1]:.1f} minutes as the other after {minutes[0]:.1f}",
            word([rounds[1] <= rounds[0] / 2, minutes[1] <= minutes[0] / 2]),
        ),
        (
            "A Matern 5/2 kernel beats the usual squared exponential",
            f"motifs: the best so far is lower by {100 * motif_lead[0]:.3f} points (standard error "
            f"{100 * motif_lead[1]:.3f})",
            word([motif_lead[0] > 2 * motif_lead[1]]),
        ),
        (
            "On a model of Wikipedia's topics it beats a grid with far fewer tries",
            f"it finds the best of 288 settings within 50 tries in {there_by_50:.0%} of the "
            f"searches, and is at {topic_end:.1f} then; by chance it is {topic_chance:.1f} after 100",
            word([there_by_50 >= 0.5, topic_end < topic_chance]),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
