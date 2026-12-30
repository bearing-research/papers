# @name The main claims, tested
NOTHING = ("", "not tested")
own = claims["verdict"]
best_rows = linear_table.loc[linear_table.groupby(["task", "who"])["cost"].idxmin()]
wrong_reviews = best_rows[best_rows["task"] == "reviews"].set_index("who")["wrong on new, %"]
wrong_digits = network_table["wrong on new, %"]
good = tuning["of 40"]
next_good = good.drop("Adam").max()

# Reddi's problem: what was paid too much per step should go to zero as the steps go on.
paid = convex.pivot(index=["method", "step size"], columns="steps", values="paid too much per step")
fell = paid[COUNTS[-1]] / paid[COUNTS[-5]]  # over the last tenfold of steps
adam_fell = fell[[name.startswith("Adam") for name, _ in fell.index]]
adam_paid = paid.loc[adam_fell.index, COUNTS[-1]]

MAIN = [
    (
        "Adam matches SGD with momentum on digits, and both are faster than AdaGrad",
        "section 6.1; its figure 1",
        (costs_as(shrunk, "Adam", "SGD", "AdaGrad"), word(own[n] == "holds" for n in (0, 1))),
        (
            "with steps that do not shrink: " + costs_as(constant, "Adam", "SGD", "AdaGrad"),
            word(
                [at_most(0.05, constant["Adam"], constant["SGD"])]
                + [not at_most(0.05, constant["AdaGrad"], constant[who]) for who in ("Adam", "SGD")]
            ),
        ),
    ),
    (
        "On sparse data it matches AdaGrad, and both beat SGD by a large margin",
        "section 6.1; its figure 1",
        (
            costs_as(reviews_best, "Adam", "AdaGrad", "SGD"),
            word(own[n] == "holds" for n in (2, 3)),
        ),
        (
            "new reviews wrong: "
            + ", ".join(f"{who} {wrong_reviews[who]:.1f}%" for who in ("Adam", "AdaGrad", "SGD")),
            word(
                [at_most(0.05, wrong_reviews["Adam"], wrong_reviews["AdaGrad"])]
                + [
                    not at_most(0.10, wrong_reviews["SGD"], wrong_reviews[who])
                    for who in ("Adam", "AdaGrad")
                ]
            ),
        ),
    ),
    (
        "It trains a network with dropout better than four other methods",
        "section 6.2; its figure 2",
        (claims["here"][4], own[4]),
        (
            "new digits wrong: " + ", ".join(f"{who} {w:.2f}%" for who, w in wrong_digits.items()),
            word([wrong_digits["Adam"] <= wrong_digits.min() + 0.1]),
        ),
    ),
    (
        "It needs little tuning, and its usual settings are good",
        "abstract; its algorithm 1",
        (claims["here"][5], own[5]),
        (
            f"{good['Adam']} of 40 step sizes are good with Adam, {next_good} with the next method",
            word([good["Adam"] > next_good + 1]),
        ),
    ),
    (
        "It does not matter how the gradients are scaled",
        "abstract; section 2.1",
        (claims["here"][6], own[6]),
        NOTHING,
    ),
    (
        "Its correction is needed when beta2 is close to 1",
        "section 6.4; its figure 4",
        (claims["here"][7], own[7]),
        NOTHING,
    ),
    (
        "It gets there on every convex problem",
        "abstract; section 4, a proof",
        NOTHING,
        (
            f"not on Reddi's: after a million steps it still pays {adam_paid.min():.2f} to "
            f"{adam_paid.max():.2f} too much per step",
            word(share <= 0.5 for share in adam_fell),
        ),
    ),
    (
        "It trains convolutional networks far faster than AdaGrad",
        "section 6.3; its figure 3",
        NOTHING,
        NOTHING,
    ),
    ("It is faster than the quasi-Newton method SFO", "section 6.2", NOTHING, NOTHING),
]
main_claims = pd.DataFrame(
    [(claim, where, *here, *beyond) for claim, where, here, beyond in MAIN],
    columns=["main claim", "where", "on its own setup", "there", "beyond it", "beyond"],
)
main_claims
