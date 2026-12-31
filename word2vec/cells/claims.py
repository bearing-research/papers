# @name What the paper says, checked
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    if not marks:
        raise ValueError("nothing was checked")
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


def between(values, digits=1):
    return f"{min(values):.{digits}f} to {max(values):.{digits}f}"


def clearly(one, other, count):
    """Whether one share of right answers, in %, is above another by more than chance gives."""
    return one - other > 2 * (100 * (one + other) / count) ** 0.5


def of(way, left_out, what="all"):
    """What each start reached."""
    chosen = ways[(ways["way"] == way) & (ways["left out"] == left_out)]
    return chosen[what].to_numpy()


few, many, branch, contrast = WAYS
saved = {name: of(name, False, "minutes") / of(name, True, "minutes") for name in (few, branch)}
rarer = rare[rare["questions"] == "rarer half"].groupby(["way", "left out"])["right"]
low, high = rarer.min(), rarer.max()
by_power = powers.groupby("power")["all"]
phrase_right = phrase_ways["frequent ones left out"]
grown = growth.pivot(index="words, millions", columns="way", values="all")
together, first, second = (100 * added[what].mean() for what in ("sum", "first", "second"))
claims = pd.DataFrame(
    [
        (
            "False words beat the tree on analogies",
            f"{between(of(few, False))}% right with 5 and {between(of(many, False))}% with 15, "
            f"against {between(of(branch, False))}% with the tree",
            word(of(name, False).min() > of(branch, False).max() for name in (few, many)),
        ),
        (
            "They are a little better than noise contrast",
            f"{between(of(few, False))}% against {between(of(contrast, False))}%",
            word([of(few, False).min() > of(contrast, False).max()]),
        ),
        (
            "Leaving out most of the frequent words is several times faster, and better",
            f"{between(np.concatenate(list(saved.values())))} times as fast; {few} from "
            f"{of(few, False).mean():.1f} to {of(few, True).mean():.1f}%, the tree from "
            f"{of(branch, False).mean():.1f} to {of(branch, True).mean():.1f}%",
            word(
                mark
                for name in (few, branch)
                for mark in (saved[name].min() >= 2, of(name, True).min() > of(name, False).max())
            ),
        ),
        (
            "It makes rare words better",
            f"rarer half of the questions: {few} from {rarer.mean()[few, False]:.1f} to "
            f"{rarer.mean()[few, True]:.1f}%, the tree from {rarer.mean()[branch, False]:.1f} to "
            f"{rarer.mean()[branch, True]:.1f}%",
            word(low[name, True] > high[name, False] for name in (few, branch)),
        ),
        (
            "False words are best drawn by frequency to the power 3/4",
            f"{by_power.mean()[0.75]:.1f}% right, against {by_power.mean()[1.0]:.1f}% by plain "
            f"frequency and {by_power.mean()[0.0]:.1f}% with even odds",
            word(by_power.min()[0.75] > by_power.max()[other] for other in (0.0, 1.0)),
        ),
        (
            "For phrases the tree is best, once frequent words are left out",
            f"{phrase_right[branch]:.1f}% right, against {phrase_right[many]:.1f} and "
            f"{phrase_right[few]:.1f}% with 15 and 5 false words",
            word(
                clearly(phrase_right[branch], phrase_right[name], len(asked_too))
                for name in (few, many)
            ),
        ),
        (
            "Adding two words gives what they mean together",
            f"the wanted word is among the nearest five of {together:.0f}% of {len(added)} sums, "
            f"and of {first:.0f} and {second:.0f}% of the words alone",
            word([together >= 50, together > max(first, second)]),
        ),
        (
            "More text makes better words",
            "; ".join(
                f"{name}: " + ", ".join(f"{right:.1f}" for right in grown[name])
                for name in (few, branch)
            )
            + "% right as the text doubles",
            word((np.diff(grown[name]) > 0).all() for name in (few, branch)),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
