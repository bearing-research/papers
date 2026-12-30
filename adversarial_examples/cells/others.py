# @name Twelve networks together, noise, and a ruler
def together(team, x, y=None):
    """The average of the networks' probabilities and, with the answers, how its loss changes with
    each pixel."""
    given = [scores(network, x) for network in team]
    chance = [chances(score.astype("f8")) for score, _ in given]
    if y is None:
        return np.mean(chance, axis=0)
    right = np.stack([p[np.arange(len(y)), y] for p in chance])
    share = (right / right.sum(axis=0))[:, :, None]
    backs = np.stack([miss(score.astype("f8"), y) for score, _ in given]) * share
    backs = (backs / np.abs(backs).max(axis=(0, 2), keepdims=True)).astype("f4")
    return sum(
        slopes(network, seen, back)[1]
        for network, (_, seen), back in zip(team, given, backs, strict=True)
    )


team = networks["dropout alone"]
all_attacked = test_x + np.float32(EPS) * np.sign(together(team, test_x, test_y))
one_attacked = fast_sign(team[0], test_x, test_y)
team_errors = {
    "as they are": judge(together(team, test_x), test_y)[0],
    "all attacked": judge(together(team, all_attacked), test_y)[0],
    "one attacked": judge(together(team, one_attacked), test_y)[0],
}

rubbish = np.random.default_rng(0).normal(size=(10_000, 784)).astype("f4")
named = {
    "maxout": np.mean([(chances(scores(n, rubbish)[0]).max(1) > 0.5).mean() for n in maxouts]),
    "softmax": np.mean(
        [(chances(scores(n, rubbish)[0]).max(1) > 0.5).mean() for n in networks["softmax"]]
    ),
    "RBF network": np.mean([(np.exp(-distances(r, rubbish)).max(1) > 0.5).mean() for r in rbfs]),
}


def rounded(x):
    """Ink or no ink."""
    return (x > 0.5).astype("f4")


# An attack that knows of the rounding looks for its way from the rounded picture.
ruler = pd.DataFrame(
    [
        {
            "clean": fooled(n, rounded(test_x), test_y)[0],
            "attacked": fooled(n, rounded(fast_sign(n, test_x, test_y)), test_y)[0],
            "knowing": fooled(
                n,
                rounded(test_x + fast_sign(n, rounded(test_x), test_y) - rounded(test_x)),
                test_y,
            )[0],
        }
        for n in maxouts
    ]
).mean()
pd.DataFrame(
    [
        ("Twelve networks, asked together: wrong", team_errors["as they are"]),
        ("... when the attack is on all twelve", team_errors["all attacked"]),
        ("... when it is on one of them", team_errors["one attacked"]),
        ("Pure noise named a digit, over 50% sure: maxout", named["maxout"] * 100),
        ("... softmax", named["softmax"] * 100),
        ("... RBF network", named["RBF network"] * 100),
        ("Every pixel rounded to ink or no ink, then maxout: wrong", ruler["clean"]),
        ("... when attacked", ruler["attacked"]),
        ("... when the attack knows of the rounding", ruler["knowing"]),
    ],
    columns=["test", "%"],
).round(2)
