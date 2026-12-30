# @name What the paper says, checked
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    if not marks:
        raise ValueError("nothing was checked")
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


def at_most(share, cost, than):
    """Is a cost at most this share above another? A missing one must not pass for a failure."""
    if np.isnan(cost) or np.isnan(than):
        raise ValueError("a result is missing")
    return cost <= (1 + share) * than


def costs_as(costs, *names):
    return ", ".join(f"{name} {costs[name]:.3f}" for name in names)


fits = linear_table.set_index(["task", "shrinking steps", "who"])["cost"]
shrunk, constant = fits["digits"][True], fits["digits"][False]
best_fits = linear_table.groupby(["task", "who"])["cost"].min()
reviews_best = best_fits["reviews"]
deep = network_table["cost"]

# Adam with the settings its paper gives, against its best step size on each problem.
adam_ends = ends[(ends["method"] == "Adam") & ~ends["shrinking steps"]].set_index("size")
adam_deep = network[(network["method"] == "Adam") & (network["pass"] == LONG)]
adam_deep = adam_deep.set_index("size")["cost"]


def usual(costs):
    return costs[np.isclose(costs.index, 0.001)].item()


as_given = {
    "digits": usual(adam_ends[adam_ends["task"] == "digits"]["cost"]) / best_fits["digits", "Adam"],
    "reviews": usual(adam_ends[adam_ends["task"] == "reviews"]["cost"]) / reviews_best["Adam"],
    "network": usual(adam_deep) / deep["Adam"],
}
moved = scaled.set_index(["method", "gradients multiplied"])["against no change"]
OWN = "each weight its own, 0.01 to 100"
trained = correction[(correction["beta1"] == 0.9) & (correction["beta2"] == 0.9999)]
trained = trained.pivot(index="size", columns="correct", values="cost")
usable = trained <= 1.1 * trained["corrected"].min()

claims = pd.DataFrame(
    [
        (
            "Logistic regression on digits: Adam does as well as SGD with momentum",
            costs_as(shrunk, "Adam", "SGD"),
            word([at_most(0.05, shrunk["Adam"], shrunk["SGD"])]),
        ),
        (
            "There, both do better than AdaGrad, with steps that shrink as 1/√t",
            costs_as(shrunk, "AdaGrad"),
            word(not at_most(0.05, shrunk["AdaGrad"], shrunk[who]) for who in ("Adam", "SGD")),
        ),
        (
            "Film reviews: Adam does as well as AdaGrad",
            costs_as(reviews_best, "Adam", "AdaGrad"),
            word([at_most(0.05, reviews_best["Adam"], reviews_best["AdaGrad"])]),
        ),
        (
            "There, both beat SGD by a large margin (its figure: by about 45%)",
            f"{costs_as(reviews_best, 'SGD')}: "
            f"{100 * (reviews_best['SGD'] / reviews_best['Adam'] - 1):.0f}% above Adam",
            word(
                not at_most(0.10, reviews_best["SGD"], reviews_best[who])
                for who in ("Adam", "AdaGrad")
            ),
        ),
        (
            "A network with dropout: Adam ends with the lowest cost of five methods",
            f"after {LONG} passes, not its 200: {costs_as(deep, *deep.index)}",
            word([at_most(0, deep["Adam"], deep.min())]),
        ),
        (
            "The settings it gives, 0.001 first of all, are good ones",
            "their cost against Adam's best step size: "
            + ", ".join(f"{100 * (share - 1):+.0f}% on {on}" for on, share in as_given.items()),
            word(at_most(0.25, share, 1.0) for share in as_given.values()),
        ),
        (
            "Rescaling each weight's gradient changes nothing",
            f"cost {100 * (moved['Adam', OWN] - 1):+.2f}% with factors of 0.01 to 100; "
            f"SGD's {100 * (moved['SGD, momentum 0.9', OWN] - 1):+.0f}%",
            word([abs(moved["Adam", OWN] - 1) <= 0.01]),
        ),
        (
            "Its correction matters when beta2 is close to 1",
            f"at 0.9999, {usable['corrected'].sum()} of {len(usable)} step sizes end within 10% "
            f"of the best with it, {usable['not corrected'].sum()} without; best cost "
            f"{trained['corrected'].min():.1f} and {trained['not corrected'].min():.1f}",
            word(
                [
                    usable["not corrected"].sum() < usable["corrected"].sum()
                    or trained["not corrected"].min() > 1.01 * trained["corrected"].min()
                ]
            ),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
