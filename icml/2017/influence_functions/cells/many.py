# @name Take many pictures out
# @timeout 3600
SHARES = (0.001, 0.01, 0.05, 0.1, 0.2)


def take_out_many(new, seed):
    """Groups of pictures, drawn at random or the ones said to have helped the most."""
    slope = ten.slope_at(x_new[new], new_y[new])
    change = ten.predicted(ten.solve(slope))
    ways = {"drawn at random": np.random.default_rng(seed).permutation(len(ten.y))}
    ways["the most helpful"] = np.argsort(-change)
    sizes = [
        (way, share, order[: int(share * len(ten.y))])
        for way, order in ways.items()
        for share in SHARES
    ]
    before = loss_of(ten.weights, x_new[[new]], new_y[[new]])[0]
    again = ten.without([group for _, _, group in sizes])
    return [
        {
            "new digit": new,
            "taken out": way,
            "share, %": 100 * share,
            "predicted": change[group].sum(),
            "actual": loss_of(weights, x_new[[new]], new_y[[new]])[0] - before,
        }
        for (way, share, group), weights in zip(sizes, again, strict=True)
    ]


many = pd.DataFrame([row for n, new in enumerate(asked) for row in take_out_many(new, n)])
many.groupby(["taken out", "share, %"])[["predicted", "actual"]].mean().reset_index().round(3)
