# @name What the paper says, checked
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


# Three tasks: how far each is, at the end, below a network that has just learned only that.
CLOSE = 3  # points; the paper's own EWC is 2.2 short on task C
ends = three_ends.set_index(["method", "strength", "task"])
alone = ends.loc[("plain", 0, "C"), "after C"]
short = (alone - ends["after C"]).groupby(level=["method", "strength"]).max()
best_equal, best_ewc = short["equal springs"].idxmin(), short["EWC"].idxmin()
plain_a = ends.loc[("plain", 0, "A")]
ewc_ends = ends.xs(("EWC", best_ewc))["after C"]
equal_new = ends.xs(("equal springs", STRENGTH["equal springs"]))

# Ten tasks: how much the average falls from two tasks to ten.
fall = {m: after(m, 2) - after(m, 10) for m in ("EWC", "dropout")}
paper_fall = PAPER_TEN.loc[2] - PAPER_TEN.loc[10]
first, last = overlap.loc[1], overlap.loc[6]

claims = pd.DataFrame(
    [
        (
            "Trained plainly, task A falls from 97.3% to 92.6% after B, and to 87.0% after C",
            f"{plain_a['after A']:.1f}% to {plain_a['after B']:.1f}% and {plain_a['after C']:.1f}%",
            word(
                [
                    plain_a["after B"] < plain_a["after A"] - 1,
                    plain_a["after C"] < plain_a["after B"] - 1,
                    # At least half of what the paper sees it lose.
                    plain_a["after A"] - plain_a["after C"] > (97.3 - 87.0) / 2,
                ]
            ),
        ),
        (
            "Equal springs keep task A, but then B and C cannot be learned properly",
            f"with strong ones, B only gets to {equal_new.loc['B', 'after B']:.1f}% and "
            f"C to {equal_new.loc['C', 'after C']:.1f}%; at the best strength, the worst of the "
            f"three tasks ends {short['equal springs', best_equal]:.1f} points short",
            word([short["equal springs"].min() > CLOSE]),
        ),
        (
            "With EWC the network learns B and C well and does not forget A",
            ", ".join(f"{task} {right:.1f}%" for task, right in ewc_ends.items())
            + f", where one task alone gets {alone:.1f}%",
            word(ewc_ends > alone - CLOSE),
        ),
        (
            "With EWC, the average over ten tasks is 96.9%",
            f"{after('EWC', 10):.1f}%, within 2 points, with a 25th of the training",
            word([abs(after("EWC", 10) - PAPER_TEN["EWC"][10]) < 2]),
        ),
        (
            "EWC's errors grow only modestly: 1.4 points from two tasks to ten",
            f"{fall['EWC']:.1f} points",
            word([fall["EWC"] < 2 * paper_fall["EWC"]]),
        ),
        (
            "Dropout does not get there: it falls by 18.8 points",
            f"{fall['dropout']:.1f} points",
            word([fall["dropout"] > paper_fall["dropout"] / 2]),
        ),
        (
            "The more two tasks differ, the fewer weights they share near the input",
            f"in the first layer {first['8 x 8']:.2f} when they differ a little, "
            f"{first['26 x 26']:.2f} when they differ a lot",
            word([first["8 x 8"] - first["26 x 26"] > (0.79 - 0.30) / 2]),
        ),
        (
            "Near the output they share weights even then",
            f"in the last hidden layer {last['26 x 26']:.2f}, against {last['8 x 8']:.2f}",
            word(
                [last["8 x 8"] - last["26 x 26"] < 0.1, overlap["26 x 26"].is_monotonic_increasing]
            ),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
