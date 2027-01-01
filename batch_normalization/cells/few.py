# @name Learning from 5,000 digits, with and without dropout
# @timeout 3600
few_digits = digits | {"learn": tuple(part[:5000] for part in digits["learn"])}


def with_dropout(normed, drop, seed):
    size, rate = best[normed]["first weights"], best[normed]["rate"]
    net = start(seed, LAYERS, size, normed)
    *_, (_, net) = learn(net, seed, few_digits, 15000, rate, looks=1, drop=drop)
    return (
        normed,
        drop,
        seed,
        *(percent_right(net, few_digits, part) for part in ("learn", "choose", "test")),
    )


few = pd.DataFrame(
    side_by_side(
        with_dropout,
        [(n, drop, s) for n in (False, True) for drop in (0.0, 0.1, 0.2, 0.5) for s in range(3)],
    ),
    columns=["normalized", "dropout", "start", "right on its own", "held back", "new digits"],
)
few.drop(columns="start").groupby(["normalized", "dropout"]).mean().round(2).reset_index()
