# @name What the paper says, checked
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    if not marks:
        raise ValueError("nothing was checked")
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


def listed(values, digits=1):
    return ", ".join(f"{v:,.{digits}f}" for v in values)


FOUR = "computer use, house prices, incomes and forests"
by = table.pivot(index="data", columns="machine").loc[list(DATA)]
quick, whole = ["waves", "grids"], ["exact, gaussian", "exact, laplace"]
better = by["error"][quick].idxmin(axis=1)
behind = by["error"][quick].min(axis=1) - by["error"][whole].min(axis=1)
share = 100 * behind / (today["always the average"] - by["error"][whole].min(axis=1))


def times_faster(column):
    """How many times as fast the better of the two is as the faster exact machine."""
    ours = pd.Series({name: by.loc[name, (column, better[name])] for name in by.index})
    return by[column][whole].min(axis=1) / ours


learning, using = times_faster("seconds to learn"), times_faster("microseconds a new row")
large = by.index[table.groupby("data")["rows"].first().loc[by.index] > 10000]
all_rows = forests[forests["rows"] == forests["rows"].max()]
wrong = all_rows[all_rows["way"] == "grids"].set_index("count")["error"]
waves_wrong = all_rows[all_rows["way"] == "waves"]["error"].iloc[0]
numbers = by["error"].loc[["computer use", "house prices"]]
grown = forests[(forests["way"] == "grids") & (forests["count"] == 50)]
grown = grown.sort_values("rows")["error"].to_numpy()
cut = 100 * (1 - grown[1:] / grown[:-1])

claims = pd.DataFrame(
    [
        (
            "The more random features, the closer they come to the kernel",
            f"the largest miss falls as the count to the power {falls['waves']:.2f} for waves and "
            f"{falls['grids']:.2f} for grids; theory says -0.5",
            word(-0.6 <= fall <= -0.4 for fall in falls.values()),
        ),
        (
            "They are as accurate as the machine with the kernel itself",
            f"the better kind is behind the better kernel by {listed(behind, 2)} points on {FOUR}, "
            f"or {listed(share, 0)}% of what the kernel gains over always answering the average",
            word((behind <= 1) & (share <= 10)),
        ),
        (
            "They learn much faster",
            f"{listed(learning[large], 0)} times as fast on {', '.join(large)}; "
            f"{learning['computer use']:.0f} times on computer use, with fewer rows",
            word(learning[large] >= 10),
        ),
        (
            "They are much faster to use on a new row",
            f"{listed(using, 0)} times as fast on {FOUR}",
            word(using >= 10),
        ),
        (
            "Waves suit smooth problems, and grids suit forests",
            f"all the forests: {waves_wrong:.1f}% wrong with waves, {wrong[50]:.1f}% with grids; "
            f"computer use and house prices: {listed(numbers['waves'], 2)} with waves, "
            f"{listed(numbers['grids'], 2)} with grids",
            word([waves_wrong - wrong[50] >= 5, *(numbers["waves"] <= numbers["grids"])]),
        ),
        (
            "A modest number of grids is enough",
            f"{listed(wrong[[1, 25, 50]])}% wrong with 1, 25 and 50 grids",
            word([wrong[25] - wrong[50] < (wrong[1] - wrong[25]) / 4]),
        ),
        (
            "More forest to learn from keeps helping, by up to 40% for each doubling",
            f"each doubling cuts the errors by {listed(cut, 0)}%",
            word([*(cut > 0), cut.max() >= 35]),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
