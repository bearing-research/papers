# @name What the paper says, checked
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    if not marks:
        raise ValueError("nothing was checked")
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


def between(values, digits=1):
    return f"{min(values):.{digits}f} to {max(values):.{digits}f}"


wrong = curves.set_index(["start", "points", "right half only", "steps"])
OURS, PLAIN = starts
cases = [(5, False), (10, False), (20, False)]


def error_of(start, shown, half, steps, what="error"):
    return wrong.loc[(start, shown, half, steps), what]


share = [
    error_of(OURS, *case, steps) / error_of(PLAIN, *case, steps)
    for case in cases
    for steps in (1, 10)
]
gains = [error_of(OURS, *case, 10) / error_of(OURS, *case, 1) for case in cases]
left = [error_of(start, 10, True, 10, "left half") for start in (OURS, PLAIN)]
mean = {name: some.mean() for name, some in named.items()}
one, five = (mean[f"convolutions, {shown} shown"] for shown in (1, 5))
flat_one, flat_five = (mean[f"plain, {shown} shown"] for shown in (1, 5))
trip = walks.set_index("start")
after = {name: trip.loc[name, ["after 1", "after 2", "after 3"]] for name in walkers}
claims = pd.DataFrame(
    [
        (
            "A start learned this way learns a new wave from a few points; a plain one does not",
            f"its error is {between(share, 2)} times that of the plain start",
            word(ratio <= 1 / 3 for ratio in share),
        ),
        (
            "It goes on getting better with more steps than it was taught for",
            f"after ten steps its error is {between(gains, 2)} times that after one",
            word(ratio < 1 for ratio in gains),
        ),
        (
            "It learned the shape: shown one half of a wave, it gets the other half too",
            f"error in the half it did not see: {left[0]:.2f}, against {left[1]:.2f}",
            word([left[0] <= left[1] / 3]),
        ),
        (
            "It reads new characters as well as methods made for that",
            f"{one:.1f}% right after one drawing and {five:.1f}% after five; the paper has 98.7 "
            "and 99.9, matching nets 98.1 and 98.9",
            word([one >= 97.7, one > 98.1, five >= 98.9, five > 98.9]),
        ),
        (
            "Without convolutions it is still far better than a network with a memory",
            f"{flat_one:.1f} and {flat_five:.1f}%; the paper has 89.7 and 97.5, the network with a "
            "memory 82.8 and 94.9",
            word([flat_one > 82.8, flat_five > 94.9]),
        ),
        (
            "Leaving out the second derivatives costs almost nothing, and is a third faster",
            "the paper tried this on small photos only",
            "not tested",
        ),
        (
            "Walkers adapt to a new place in a few steps, far faster than from a plain start",
            "after one, two and three steps: "
            + "; ".join(
                f"{name} " + ", ".join(f"{total:.1f}" for total in some)
                for name, some in after.items()
            ),
            word((after[OURS] > some).all() for name, some in after.items() if name != OURS),
        ),
        ("It reads small photos, and running robots adapt too", "", "not tested"),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
