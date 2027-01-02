# @name Take one picture out, and learn again
# @timeout 3600
x, x_new = learn_x / 255, new_x / 255
ten = Softmax(x, learn_y)
missed = np.flatnonzero((x_new @ ten.weights).argmax(axis=1) != new_y)
asked = np.random.default_rng(0).choice(missed, 5, replace=False)


def shortcut(model, slope, repeats, steps=5000, scale=25, seed=0):
    """The paper's quick guess at the inverse Hessian times a slope. Each step looks at a single
    picture. `scale` keeps the steps from growing."""
    rng, total = np.random.default_rng(seed), 0
    for _ in range(repeats):
        guess = slope.copy()
        for n in rng.integers(0, len(model.x), steps):
            much = model.chance[n] * (model.x[n] @ guess)
            much -= model.chance[n] * much.sum()
            guess += slope - DECAY / scale * guess - np.outer(model.x[n] / scale, much)
        total = total + guess / scale
    return total / repeats


def fits(rows, said="predicted"):
    """For each new picture, the correlation of what was said with what happened, and how much
    happened for each 1 that was said."""
    out = []
    for new, some in rows.groupby("new digit"):
        slope = np.polyfit(some[said], some["actual"], 1)[0]
        out.append(
            {"new digit": new, "r": np.corrcoef(some[said], some["actual"])[0, 1], "slope": slope}
        )
    return pd.DataFrame(out)


rows = []
for new in asked:
    slope = ten.slope_at(x_new[new], new_y[new])
    exact = ten.predicted(ten.solve(slope))
    quick = {n: ten.predicted(shortcut(ten, slope, n)) for n in (10, 1)}
    most = np.argsort(-abs(exact))[:500]
    again = ten.without([[n] for n in most])
    before = loss_of(ten.weights, x_new[[new]], new_y[[new]])[0]
    rows.append(
        pd.DataFrame(
            {
                "new digit": new,
                "taken out": most,
                "predicted": exact[most],
                "quick, 10 repeats": quick[10][most],
                "quick, 1 repeat": quick[1][most],
                "actual": [loss_of(w, x_new[[new]], new_y[[new]])[0] - before for w in again],
            }
        )
    )
removed = pd.concat(rows, ignore_index=True)
ways = ("predicted", "quick, 10 repeats", "quick, 1 repeat")
fits_by_way = [fits(removed, way).assign(formula=way) for way in ways]
pd.concat(fits_by_way, ignore_index=True)[["formula", "new digit", "r", "slope"]].round(4)
