# @name What the paper says, checked
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    if not marks:
        raise ValueError("nothing was checked")
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


every_search = [*setting_runs["rounds"], *client_runs["rounds"], *(r for r, _ in pushed.values())]
if not np.isfinite(every_search).all():
    raise ValueError("a search for the step size never read 97 of 100 digits right")

middle = mixes[mixes["share"].isin([0, 0.5, 1])].pivot_table(
    index=["start from", "pair"], columns="share", values="loss"
)
parents = middle[[0, 1]]
needed = setting_runs.set_index(["digits", "passes", "batch"])["rounds"]
ONE_STEP, MOST_WORK = (1, "all"), (10, "10")
fewer = {
    how: (needed[(how, *ONE_STEP)] / needed[how].drop(ONE_STEP)).sort_values(ascending=False)
    for how in holds
}
goes_with = {
    how: some["steps a round"].rank().corr(some["rounds"].rank())
    for how, some in setting_runs.groupby("digits")
}
by_clients = client_runs.set_index(["digits", "batch", "clients a round"])["rounds"]
at_end = end_table.groupby("passes")["best share read right"].mean()


def from_one_to_ten(how, batch):
    return by_clients[how, batch, 1] / by_clients[how, batch, 10]


claims = pd.DataFrame(
    [
        (
            "The average of two networks works if they begin from the same start, and only then",
            "loss half-way, next to the better and the worse of the two: "
            + "; ".join(
                f"{start} start {middle.loc[start, 0.5].mean():.2f}, "
                f"{parents.loc[start].min(axis=1).mean():.2f} and "
                f"{parents.loc[start].max(axis=1).mean():.2f}"
                for start in ("the same", "their own")
            ),
            word(
                [
                    (middle.loc["the same", 0.5] < parents.loc["the same"].min(axis=1)).all(),
                    (middle.loc["their own", 0.5] > parents.loc["their own"].max(axis=1)).all(),
                ]
            ),
        ),
        (
            "It needs 10 to 100 times fewer rounds than one step per round",
            f"digits mixed: {needed[('mixed', *ONE_STEP)]:.0f} rounds with one step, "
            f"{needed['mixed'].min():.0f} at best, {fewer['mixed'].max():.0f} times fewer",
            word([fewer["mixed"].max() >= 10]),
        ),
        (
            "It also works when the clients hold different data",
            f"digits split: {needed[('split', *ONE_STEP)]:.0f} rounds with one step; the settings "
            f"need {fewer['split'].min():.1f} to {fewer['split'].max():.1f} times fewer",
            word([fewer["split"].min() > 1, fewer["split"].max() >= 2]),
        ),
        (
            "The more a client works between rounds, the fewer rounds",
            "rank correlation of steps a round and rounds: "
            + ", ".join(f"{goes_with[how]:.2f} ({how})" for how in holds),
            word(goes_with[how] <= -0.8 for how in holds),
        ),
        (
            "More clients a round help with small batches, and little with whole ones",
            "times fewer rounds with 10 clients than with 1: batches of 10 "
            f"{from_one_to_ten('mixed', '10'):.1f} (mixed) and "
            f"{from_one_to_ten('split', '10'):.1f} (split), whole ones "
            f"{from_one_to_ten('mixed', 'all'):.1f}",
            word(
                [
                    from_one_to_ten("mixed", "10") >= 2,
                    from_one_to_ten("split", "10") >= 2,
                    from_one_to_ten("mixed", "all") < 1.5,
                ]
            ),
        ),
        (
            "It ends at a higher accuracy than one step per round",
            f"digits mixed, read right at best: {at_end[10]:.2%} and {at_end[1]:.2%}",
            word([at_end[10] >= at_end[1] + 0.001]),
        ),
        (
            "Too much work between rounds can make it stall or fall apart",
            "the paper saw it with a network for text",
            "not tested",
        ),
        (
            "On text split by speaker it does even better than on mixed text",
            "no text here",
            "not tested",
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
