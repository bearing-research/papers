# @name What the paper says, checked
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    if not marks:
        raise ValueError("nothing was checked")
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


low, plain_il, il, rl = (
    shoppers.loc[name]
    for name in (
        "simple rule",
        "trained, types the instruction",
        "trained",
        "trained, then rewarded",
    )
)
top = max(il["right"], rl["right"])
perfect_plain = oracle.loc["the instruction", "right"]
PARTS = ["attributes", "options", "type", "price"]


def pair(one, digits=1):
    return f"{one['score']:.{digits}f} and {one['right']:.{digits}f}%"


claims = pd.DataFrame(
    [
        (
            "The trained shopper beats a simple rule by far",
            f"score and success {pair(il)}, against {pair(low)}",
            word([il["score"] >= low["score"] + 10, il["right"] >= 2 * low["right"]]),
        ),
        (
            "Rewards afterwards raise its score a little, and not its success",
            f"{pair(rl)} after rewards, {pair(il)} before",
            word([rl["score"] > il["score"], abs(rl["right"] - il["right"]) <= 3]),
        ),
        (
            "Learning what to type helps, but less than choosing well",
            f"{pair(plain_il)} when it types the instruction as it is, {pair(il)} when it types "
            "what it learned to",
            word(
                0 < il[what] - plain_il[what] < (il[what] - low[what]) / 2
                for what in ("score", "right")
            ),
        ),
        (
            "After rewards it looks around less",
            f"{rl['pages']:.1f} pages and {rl['items']:.1f} products a trip, "
            f"against {il['pages']:.1f} and {il['items']:.1f}",
            word(rl[what] < il[what] for what in ("pages", "items")),
        ),
        (
            "The choices on a product's page, such as its color, go wrong most",
            "right choices: "
            + ", ".join(f"{one['options']:.0f}%" for one in (low, il, rl))
            + "; the next lowest part: "
            + ", ".join(f"{one[PARTS].drop('options').min():.0f}%" for one in (low, il, rl)),
            word(one[PARTS].idxmin() == "options" for one in (low, il, rl)),
        ),
        (
            "Choosing is what holds it back: with a perfect choice a plain search does well",
            f"{perfect_plain:.1f}% success, {perfect_plain - top:.0f} points above the "
            "best trained shopper",
            word([perfect_plain >= 70, perfect_plain - top >= 40]),
        ),
        (
            "It must know language beforehand, people are far better, and it also works on Amazon",
            "",
            "not tested",
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
