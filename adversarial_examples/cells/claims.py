# @name What the paper says, checked
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    if not marks:
        raise ValueError("nothing was checked")
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


def lower_by(table, kind, than, measure="wrong, %"):
    """How much lower one kind of network's number is than another's, in points, and the standard
    error of that. The networks are paired: each pair starts from the same weights."""
    first, second = (
        table.loc[table["network"] == name, measure].to_numpy() for name in (than, kind)
    )
    away = first - second
    return away.mean(), away.std(ddof=1) / len(away) ** 0.5


SURE, HIT = "sure of the wrong answer, %", "wrong when attacked, %"
soft, maxout = attacked.loc["softmax"], attacked.loc["maxout"]
line = straight.mean()
plain, taught = defence.loc[LONG].loc["dropout alone"], defence.loc[LONG].loc["trained on attacks"]
gain, gain_error = lower_by(runs[runs["rounds"] == LONG], "trained on attacks", "dropout alone")
short = defence.loc[EPOCHS]
simple = short.loc[["noise, random signs", "noise, uniform", "small L1 decay"]]
taught_line, taught_short = (
    short.loc["softmax, trained on attacks"],
    short.loc["trained on attacks"],
)
same = transfer["the same wrong answer, %"]

claims = pd.DataFrame(
    [
        (
            "One step fools softmax on 99.9% of the digits, 79.3% sure, and maxout on 89.4%, "
            "97.6% sure",
            f"softmax {soft[HIT]:.1f}%, {soft[SURE]:.1f}% sure; maxout {maxout[HIT]:.1f}%, "
            f"{maxout[SURE]:.1f}% sure",
            word([soft[HIT] >= 95, maxout[HIT] >= 80, soft[SURE] >= 70, maxout[SURE] >= 90]),
        ),
        (
            "It is because networks are too straight. Logistic regression on 3s and 7s goes from "
            "1.6% to 99% wrong; a network's scores follow lines, and stay wrong along them",
            f"3s and 7s: {two_clean:.1f}% to {two_attacked:.1f}%; R squared of a line "
            f"{line['R squared of a line']:.3f}; {line['still wrong up to 0.5, %']:.1f}% stay so",
            word(
                [
                    two_clean < 3 and two_attacked >= 95,
                    line["R squared of a line"] >= 0.95,
                    line["still wrong up to 0.5, %"] >= 90,
                ]
            ),
        ),
        (
            "Softmax is fooled by examples made on maxout, and where both are wrong gives the same "
            "wrong answer 84.6% of the time, an RBF network 54.3%",
            f"softmax fooled on {transfer.loc['softmax', 'wrong, %']:.1f}%; the same answer "
            f"{same['softmax']:.1f}%, RBF {same['RBF network']:.1f}%",
            word(
                [
                    transfer.loc["softmax", "wrong, %"] >= 50,
                    same["softmax"] >= 70,
                    same["softmax"] > same["RBF network"],
                ]
            ),
        ),
        (
            "Training on attacks lowers the error on plain digits from 0.94 to 0.84%, beyond "
            "what dropout does",
            f"{plain['wrong, %']:.2f} to {taught['wrong, %']:.2f}%, {gain:.2f} points "
            f"(standard error {gain_error:.2f})",
            word([gain >= 0.05 and gain > 2 * gain_error]),
        ),
        (
            "It makes the network somewhat resistant: fooled on 17.9%, not 89.4%, and on 19.6% by "
            "examples made on a network trained without",
            f"{taught['attacked, %']:.1f}%, not {plain['attacked, %']:.1f}%; "
            f"{taught['attacked through another, %']:.1f}% through another network",
            word([taught["attacked, %"] <= 35, taught["attacked through another, %"] <= 35]),
        ),
        (
            "Noise as large does not: still fooled on 86.2% (random signs) and 90.4% (uniform). "
            "Nor does a small L1 decay",
            f"fooled on {', '.join(f'{v:.1f}' for v in simple['attacked, %'])}%; plain digits "
            f"wrong {', '.join(f'{v:.2f}' for v in simple['wrong, %'])}%, trained on attacks "
            f"{taught_short['wrong, %']:.2f}%",
            word(
                [*(simple["attacked, %"] >= 70), *(simple["wrong, %"] > taught_short["wrong, %"])]
            ),
        ),
        (
            "A linear model cannot learn to resist",
            f"softmax trained on attacks is fooled on {taught_line['attacked, %']:.1f}%, maxout on "
            f"{taught_short['attacked, %']:.1f}%",
            word([taught_line["attacked, %"] >= 2 * taught_short["attacked, %"]]),
        ),
        (
            "An RBF network is fooled on 55.4%, but only 1.2% sure of it, and 60.6% sure on plain "
            "digits",
            f"fooled on {rbf_table[HIT]:.1f}%, {rbf_table[SURE]:.1f}% sure; "
            f"{rbf_table['sure of its answers, %']:.1f}% sure on plain digits",
            word([rbf_table[SURE] <= 10, rbf_table["sure of its answers, %"] >= 40]),
        ),
        (
            "Twelve networks together are fooled on 91.1%, and on 87.9% when one is attacked",
            f"{team_errors['all attacked']:.1f}% and {team_errors['one attacked']:.1f}%",
            word([team_errors["all attacked"] >= 80, team_errors["one attacked"] >= 70]),
        ),
        (
            "Pure noise is named a digit, over 50% sure: by maxout 98.35% of the time, by softmax "
            "59.8%, by an RBF network never",
            f"{named['maxout']:.1%}, {named['softmax']:.1%}, {named['RBF network']:.1%}",
            word([named["maxout"] >= 0.8, named["softmax"] >= 0.4, named["RBF network"] <= 0.05]),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
