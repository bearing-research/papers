# @name The main claims, tested
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


UNTESTED = ("", "not tested")
others = split_costs.set_index("groups").drop("race")
quarter = others["Equal opportunity"] < others["Demographic parity"] / 4
odds_times = others["Equalized odds"] / others["Equal opportunity"]
MAIN = [
    (
        "Equal opportunity keeps much more profit than demographic parity",
        "section 1.1; under a quarter of the cost, section 7",
        (
            f"it costs {cost['Equal opportunity'] / cost['Demographic parity']:.0%} as much",
            word([cost["Equal opportunity"] < cost["Demographic parity"] / 4]),
        ),
        (f"under a quarter for {quarter.sum()} of {len(others)} other groupings", word(quarter)),
    ),
    (
        "Equal opportunity keeps more profit than equalized odds",
        "section 2.1; over twice the cost, section 7",
        (
            f"equalized odds costs {cost['Equalized odds'] / cost['Equal opportunity']:.1f} times as much",
            word([cost["Equalized odds"] > 2 * cost["Equal opportunity"]]),
        ),
        (
            f"at least {odds_times.min():.1f} times as much for {len(others)} other groupings",
            word(odds_times > 2),
        ),
    ),
    (
        "It moves the cost of poor prediction from the group to the lender, who can then improve it",
        "abstract",
        UNTESTED,
        UNTESTED,
    ),
]
main_claims = pd.DataFrame(
    [(claim, where, *own, *beyond) for claim, where, own, beyond in MAIN],
    columns=["main claim", "where", "on its own setup", "there", "beyond it", "beyond"],
)
main_claims
