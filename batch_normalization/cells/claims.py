# @name What the paper says, checked
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    if not marks:
        raise ValueError("nothing was checked")
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


def column(kind, name):
    return runs[runs["network"] == kind].set_index("start")[name]


def gap(kind, other, name="right at the end"):
    """How far one kind is above another from the same starts, and the standard error of that."""
    away = column(kind, name) - column(other, name)
    return away.mean(), away.std() / len(away) ** 0.5


def ends(kind):
    return on_average.loc[kind, "right at the end"]


def widths(normed):
    """The best and the worst end over how wide the first weights are, at the plain one's rate."""
    here = tried[(tried["normalized"] == normed) & (tried["rate"] == KINDS["plain"][2])]
    here = here[here["first weights"] != "fitted"]["right"]
    return here.max(), here.min()


higher = gap("normalized", "plain")
steadier = {
    name: column("normalized", name) / column("plain", name)
    for name in ("middle moves", "spread moves")
}
fast = [on_average.loc[kind, "steps to 95%"] for kind in ("normalized", "plain")]
claims = pd.DataFrame(
    [
        (
            "The normalized network learns faster and ends up more accurate",
            f"95% right after {fast[0]:,.0f} steps, plain {fast[1]:,.0f}; at the end "
            f"{ends('normalized'):.2f} and {ends('plain'):.2f}% right, {higher[0]:+.2f} points "
            f"(standard error {higher[1]:.2f})",
            word(
                [
                    (column("normalized", "steps to 95%") < column("plain", "steps to 95%")).all(),
                    higher[0] > 2 * higher[1],
                ]
            ),
        ),
        (
            "The inputs of its sigmoids stay much steadier, at least twice as steady",
            "their middle moves "
            f"{on_average.loc['normalized', 'middle moves']:.1f}, plain "
            f"{on_average.loc['plain', 'middle moves']:.1f}; their spread changes by "
            f"{on_average.loc['normalized', 'spread moves']:.1f}, plain "
            f"{on_average.loc['plain', 'spread moves']:.1f}",
            word((ratio <= 0.5).all() for ratio in steadier.values()),
        ),
        (
            "It can take much higher learning rates",
            f"at 5 and 30 times the rate {ends('normalized, 5 times'):.2f} and "
            f"{ends('normalized, 30 times'):.2f}% right, plain "
            f"{ends('plain, 5 times the rate'):.2f} and {ends('plain, 30 times'):.2f}%",
            word(
                [
                    ends("normalized, 5 times") >= ends("normalized") - 0.2,
                    ends("normalized, 30 times") >= ends("normalized") - 0.2,
                    ends("plain, 30 times") < ends("plain") - 1,
                ]
            ),
        ),
        (
            "It needs less care with the first weights",
            "first weights a thousand times as wide or as narrow: "
            f"{widths(True)[1]:.1f} to {widths(True)[0]:.1f}% right, plain {widths(False)[1]:.1f} "
            f"to {widths(False)[0]:.1f}%",
            word(
                [
                    widths(True)[0] - widths(True)[1] <= 0.5,
                    widths(False)[0] - widths(False)[1] > widths(True)[0] - widths(True)[1],
                ]
            ),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
