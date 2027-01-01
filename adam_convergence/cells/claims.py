# @name What the paper says, checked
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    if not marks:
        raise ValueError("nothing was checked")
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


def clearly(gap):
    return gap[0] > 2 * gap[1]


def told(some, chosen, what):
    """Both losses of both rules, in words, and how far Adam's are above."""
    table = compare(some, chosen[chosen["what"] == what]).set_index("rule")
    return "; ".join(
        f"{name} {table.loc['AMSGrad', name]:.4f}, Adam {table.loc['Adam', name]:.4f} "
        f"(apart {gap:+.4f}, standard error {error:.4f})"
        for name, (gap, error) in (
            ("training loss", ahead(some, what, 0)),
            ("test loss", ahead(some, what, 1)),
        )
    )


# Each rule with the size of step that is best for it on that problem.
in_turn_end = {rule: last_tenth(turned[rule, own_best(rule)][0]) for rule in RULES}
regret = {rule: turned[rule, own_best(rule)][1] for rule in RULES}
by_chance_end = {
    rule: np.array([last_tenth(p) for p, _ in chanced[rule, own_best(rule, chance=True)]])
    for rule in RULES
}
all_sizes = [last_tenth(turned["Adam", one][0]) for one in SIZES]
amsgrad_worst = max(last_tenth(p) for one in SIZES for p, _ in chanced["AMSGrad", one])

spread = (
    tried[tried["what"] == "logistic regression"].groupby("rule")["training loss"].std().to_dict()
)
fall = 1 - regret["Adam"][-1] / regret["Adam"][-len(regret["Adam"]) // 10]
claims = pd.DataFrame(
    [
        (
            "On a simple convex problem Adam ends up at the worst point",
            f"at {in_turn_end['Adam']:.3f}, where 1 is the worst, and at {min(all_sizes):.3f} or "
            f"more with every size of step; average regret {regret['Adam'][-1]:.2f}",
            word([in_turn_end["Adam"] > 0.9, fall < 0.1]),
        ),
        (
            "So it does when the large slope comes by chance",
            f"at {by_chance_end['Adam'].min():.3f} or more in ten runs",
            word([(by_chance_end["Adam"] > 0.9).sum() >= 9]),
        ),
        (
            "AMSGrad gets to the best point on both",
            f"at {in_turn_end['AMSGrad']:.3f}, average regret {regret['AMSGrad'][-1]:.3f}; by chance "
            f"between {by_chance_end['AMSGrad'].min():.2f} and {by_chance_end['AMSGrad'].max():.2f}, "
            f"and as high as {amsgrad_worst:.2f} with another size of step",
            word(
                [
                    in_turn_end["AMSGrad"] < -0.9,
                    regret["AMSGrad"][-1] < regret["Adam"][-1] / 10,
                    (by_chance_end["AMSGrad"] < -0.8).sum() >= 9,
                ]
            ),
        ),
        (
            "Adam whose memory grows (AdamNC) gets there too",
            f"at {in_turn_end['AdamNC']:.3f}; by chance between {by_chance_end['AdamNC'].min():.2f} "
            f"and {by_chance_end['AdamNC'].max():.2f}",
            word([in_turn_end["AdamNC"] < -0.9, (by_chance_end["AdamNC"] < -0.9).sum() >= 9]),
        ),
        (
            "On logistic regression with digits AMSGrad does better on both losses",
            told(curves, best, "logistic regression"),
            word(clearly(ahead(curves, "logistic regression", which)) for which in (0, 1)),
        ),
        (
            "It depends less on its settings there",
            f"spread of the training loss over all settings: AMSGrad {spread['AMSGrad']:.3f}, Adam "
            f"{spread['Adam']:.3f}",
            word([spread["AMSGrad"] < spread["Adam"]]),
        ),
        (
            "On a network for digits it does better",
            told(curves, best, "a network"),
            word(clearly(ahead(curves, "a network", which)) for which in (0, 1)),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
