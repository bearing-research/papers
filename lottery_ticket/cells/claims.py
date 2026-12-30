# @name What the paper says, checked
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    if not marks:
        raise ValueError("nothing was checked")
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


def gap(better, worse, measure):
    """How far one set of trials is above another, and the standard error of that."""
    away = better.set_index("trial")[measure] - worse.set_index("trial")[measure]
    return away.mean(), away.std() / len(away) ** 0.5


def matches(table, rounds_seen):
    """Two marks a size: no slower than the whole network, and no less accurate."""
    whole = table.loc[0]
    return [
        mark
        for number in rounds_seen
        for mark in (
            table.loc[number, "best step"] <= whole["best step"],
            table.loc[number, "test at best"] >= whole["test at best"],
        )
    ]


def sooner(table, number):
    return 100 * (1 - table.loc[number, "best step"] / table.loc[0, "best step"])


def higher(table, number, measure="test at best"):
    return table.loc[number, measure] - table.loc[0, measure]


ticket = by_size.loc["winning ticket"]
fresh = by_size.loc["new first weights"]
at_random = by_size.loc["random places"]
once = by_size.loc["pruned once"]
faster = fresh.loc[7, "best step"] / ticket.loc[7, "best step"]
better = ticket.loc[7, "test at best"] - fresh.loc[7, "test at best"]
over_once = ticket["test at best"] - once["test at best"]

claims = pd.DataFrame(
    [
        (
            "At 21% and at 13.5% of the weights it is no slower than the whole network and no "
            "less accurate",
            f"best step {ticket.loc[7, 'best step']:,.0f} and {ticket.loc[9, 'best step']:,.0f}, "
            f"whole {ticket.loc[0, 'best step']:,.0f}; right {ticket.loc[7, 'test at best']:.2f} "
            f"and {ticket.loc[9, 'test at best']:.2f}%, whole {ticket.loc[0, 'test at best']:.2f}%",
            word(matches(ticket, [7, 9])),
        ),
        (
            "It learns 38% sooner at 21%, and is over 0.3 points better at 13.5%",
            f"{sooner(ticket, 7):.0f}% sooner, {higher(ticket, 9):+.2f} points",
            word([sooner(ticket, 7) >= 19, higher(ticket, 9) >= 0.15]),
        ),
        (
            "With new first weights the same small network is 2.51 times slower at 21%, and half "
            "a point worse",
            f"{faster:.2f} times, {better:.2f} points",
            word([faster >= 1.5, better >= 0.25]),
        ),
        (
            "Networks with random places are slower and worse the smaller they are",
            f"best step {ticket.loc[0, 'best step']:,.0f} whole, "
            f"{at_random.loc[7, 'best step']:,.0f} at 21%, "
            f"{at_random.loc[15, 'best step']:,.0f} at 3.6%; right "
            f"{ticket.loc[0, 'test at best']:.2f}, {at_random.loc[7, 'test at best']:.2f} and "
            f"{at_random.loc[15, 'test at best']:.2f}%",
            word(
                [
                    at_random.loc[7, "best step"] > ticket.loc[0, "best step"],
                    at_random.loc[7, "test at best"] < ticket.loc[0, "test at best"],
                    at_random.loc[15, "best step"] > at_random.loc[7, "best step"],
                    at_random.loc[15, "test at best"] < at_random.loc[7, "test at best"],
                ]
            ),
        ),
        (
            "Pruning in many rounds gives better small networks than pruning once",
            f"{over_once[9]:+.2f} points at 13.5%, {over_once[15]:+.2f} at 3.6%",
            word([over_once[9] > 0, over_once[15] > 0]),
        ),
        (
            "At the end it still does better on new digits, up to 0.35 points, with every digit "
            "it learned from right",
            f"{higher(long_table, 7, 'test at end'):+.2f} points at 21%, "
            f"{higher(long_table, 9, 'test at end'):+.2f} at 13.5%; right on its own "
            f"{long_table['train at end'].min():.2f}% or more",
            word(
                higher(long_table, number, "test at end") >= 0.15
                and long_table.loc[[0, number], "train at end"].min() >= 99.9
                for number in (7, 9)
            ),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
