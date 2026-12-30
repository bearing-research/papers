# @name Multiply the gradients
def cost_when_scaled(factors, method="Adam", size=0.001, passes=5, seed=0, **settings):
    """Logistic regression on digits, with every gradient multiplied by a number: one for all,
    or one for each weight. Returns the cost of the last pass."""
    x, y = digits[0]
    rule, usual = METHODS[method]
    rng, w, memory, t = np.random.default_rng(seed), np.zeros((784, 10)), {}, 0
    for _ in range(passes):
        order, cost = rng.permutation(len(y)), 0.0
        for at in range(0, len(y), 128):
            some = order[at : at + 128]
            p, rows = chances((x[some] @ w).astype(float)), np.arange(len(some))
            cost -= np.log(p[rows, y[some]] + 1e-300).sum()
            p[rows, y[some]] -= 1
            t += 1
            rule(w, factors * (x[some].T @ p) / len(some), memory, size, t, **usual, **settings)
    return cost / len(y)


# A number of its own for every weight, from 0.01 to 100.
own_factors = 10 ** np.random.default_rng(1).uniform(-2, 2, size=(784, 10))
FACTORS = [1, 1e-2, 1e-4, 1e-6, 1e-8, 1e-10]
rows = [("Adam", "each weight its own, 0.01 to 100", own_factors, {"size": 0.001})]
rows += [("Adam", f"all by {f:g}", f, {"size": 0.001}) for f in FACTORS]
rows += [("SGD, momentum 0.9", "each weight its own, 0.01 to 100", own_factors, {"size": 0.1})]
rows += [("SGD, momentum 0.9", f"all by {f:g}", f, {"size": 0.1}) for f in (1, 1e-2, 1e-4)]
found = side_by_side(lambda r: cost_when_scaled(r[2], r[0], **r[3]), rows)
scaled = pd.DataFrame(
    [
        {"method": m, "gradients multiplied": what, "cost": c}
        for (m, what, *_), c in zip(rows, found, strict=True)
    ]
)
usual_cost = scaled[scaled["gradients multiplied"] == "all by 1"].set_index("method")["cost"]
scaled["against no change"] = scaled["cost"] / scaled["method"].map(usual_cost)
scaled.round(4)
