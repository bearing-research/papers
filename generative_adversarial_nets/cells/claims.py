# @name What the paper says, checked
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    if not marks:
        raise ValueError("nothing was checked")
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


def between(values, digits=0):
    return f"{min(values):.{digits}f} to {max(values):.{digits}f}"


score = scores.set_index(["game", "rounds"])["score"]
best = score["long game", DIGITS.rounds]
short = [score[game, SHORT.rounds] for game in STARTED]
other = [score[game, SHORT.rounds] for game in digit_games if game not in STARTED]
broken = int(np.isnan(other).sum())
times = early[GOALS[0]] / early[GOALS[1]]
far = fits[["times as far as real, 1,000 points", "with 5,000"]]
near = (far <= 2).sum()
says = fits[["says of real", "says of made"]].to_numpy()
off = fits["off one half by"]
fresh = fits["a fresh judge is right on, %"]
second = nearness[nearness["rounds"] > POINTS.rounds / 2]["correlation"]
known = heart["times that of new ones"][1:]
usual, brief, stuck = (
    rows.set_index("start") for _, rows in varieties.groupby("judge learns", sort=False)
)
STILL_MARKS = ("kinds of digit", "apart, beside real ones")
claims = pd.DataFrame(
    [
        (
            "Two networks against each other find where the data come from",
            "at most twice as far as real points are from real ones in "
            f"{near.iloc[0]} of {len(far)} games with 1,000 points and {near.iloc[1]} with 5,000",
            word((far <= 2).groupby(fits["points"]).sum().ge(4).to_numpy().ravel()),
        ),
        (
            "In the end the judge cannot tell real from made, and says one half",
            f"it says {between(says.ravel(), 2)} on average, off one half by {between(off, 2)}, "
            f"and a fresh one is right on {between(fresh, 0)}%",
            word(
                [((says >= 0.45) & (says <= 0.55)).all(), (off <= 0.05).all(), (fresh <= 55).all()]
            ),
        ),
        (
            "On the way the judge stays near the best there is",
            f"correlation {between(second, 2)} in the second half",
            word([(second > 0.9).all()]),
        ),
        (
            "Raising log D gives much stronger slopes early than lowering log(1 - D)",
            f"{between(times, 1)} times as strong in the first 1,000 rounds; score "
            f"{between(short)}, against {np.nanmax(other):.0f} at best, and {broken} of "
            f"{len(other)} fell apart",
            word([(times >= 10).all(), min(short) > np.nanmax(other)]),
        ),
        (
            "Its digits score as well as the best before it",
            f"{best:.0f}, against 225 in the paper and 214 before it",
            word([best >= 215]),
        ),
        (
            "It has not learned the digits by heart",
            f"made digits are {between(known, 2)} times as far from the nearest as new ones are",
            word(known >= 0.9),
        ),
        (
            "A maker that learns while the judge stands still makes the same thing again and again",
            f"kinds of digit: {between(stuck[STILL_MARKS[0]], 1)}, against "
            f"{between(usual[STILL_MARKS[0]], 1)}, and {between(brief[STILL_MARKS[0]], 1)} when "
            "that stops early",
            word(
                stuck[what].max() < fair[what].min()
                for what in STILL_MARKS
                for fair in (usual, brief)
            ),
        ),
        ("It makes faces and small photos too", "", "not tested"),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
