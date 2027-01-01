# @name What the paper says, checked
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    if not marks:
        raise ValueError("nothing was checked")
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


def ahead(better, worse, kinds, shown):
    """How much more one network names right than another in the same games, and the standard
    error of that. It tells how much the games vary, not how much another start would."""
    gap = games[better, kinds, shown] - games[worse, kinds, shown]
    return gap.mean(), gap.std(ddof=1) / len(gap) ** 0.5


def clearly(gap):
    return gap[0] > 2 * gap[1]


def points(gaps):
    return ", ".join(f"{mean:+.2f} (standard error {error:.2f})" for mean, error in gaps)


def percent(name, kinds, shown):
    return games[name, kinds, shown].mean()


PAPER = {(5, 1): 98.8, (5, 5): 99.7, (20, 1): 96.0, (20, 5): 98.9}
ours = {
    (kinds, shown): percent(f"prototypes, {shown} shown", kinds, shown) for kinds, shown in GAMES
}
over_matching = [
    ahead(f"prototypes, {shown} shown", f"matching, {shown} shown", kinds, shown)
    for kinds, shown in GAMES
]
more_kinds = [
    ahead("prototypes, 1 shown", "prototypes, taught with 5 kinds", kinds, 1) for kinds in (5, 20)
]
same_shown = [
    ahead(f"prototypes, {own} shown", f"prototypes, {other} shown", 20, own)
    for own, other in ((1, 5), (5, 1))
]
claims = pd.DataFrame(
    [
        (
            "It names new characters from one or five examples: 98.8 and 99.7% right among five, "
            "96.0 and 98.9% among twenty",
            ", ".join(f"{right:.1f}" for right in ours.values())
            + "%; to hold, each has to be at most half a point lower",
            word(ours[game] >= PAPER[game] - 0.5 for game in GAMES),
        ),
        (
            "It beats matching networks",
            "points ahead in the same four: " + points(over_matching),
            word(clearly(gap) for gap in over_matching),
        ),
        (
            "It helps to teach with more kinds at a time than in the test",
            "60 in place of 5, as many drawings seen, from one among five and among twenty: "
            + points(more_kinds),
            word(clearly(gap) for gap in more_kinds),
        ),
        (
            "It is best to teach with as many examples of each as in the test",
            "over the other way, among twenty, from one and from five: " + points(same_shown),
            word(mean > 0 for mean, _ in same_shown),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
