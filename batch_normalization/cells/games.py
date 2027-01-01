# @name The paper's test on digits, from five starts
# @timeout 7200
STARTS = range(5)
plain_best, own_best = best[False], best[True]
# Name: normalized or not, how wide the first weights are drawn, the rate, and noise or not.
KINDS = {
    "plain": (False, plain_best["first weights"], plain_best["rate"], False),
    "normalized": (True, plain_best["first weights"], plain_best["rate"], False),
    "plain, a tenth of the rate": (
        False,
        plain_best["first weights"],
        0.1 * plain_best["rate"],
        False,
    ),
    "normalized, a tenth": (True, plain_best["first weights"], 0.1 * plain_best["rate"], False),
    "plain, 5 times the rate": (False, plain_best["first weights"], 5 * plain_best["rate"], False),
    "normalized, 5 times": (True, plain_best["first weights"], 5 * plain_best["rate"], False),
    "plain, 30 times": (False, plain_best["first weights"], 30 * plain_best["rate"], False),
    "normalized, 30 times": (True, plain_best["first weights"], 30 * plain_best["rate"], False),
    "normalized, its own best": (True, own_best["first weights"], own_best["rate"], False),
    "normalized, then disturbed": (
        True,
        plain_best["first weights"],
        plain_best["rate"],
        True,
    ),
}


def follow(kind, seed):
    """Right answers on new digits every 200 steps, and the 15th, 50th and 85th percentile of
    what each sigmoid of the last layer is given, as in the paper's figure 1."""
    normed, size, rate, noisy = KINDS[kind]
    some = digits["choose"][0][:1000]
    net = start(seed, LAYERS, size, normed)

    def percentiles(net, step):
        key = jax.random.fold_in(jax.random.key(99), step)
        last = run(net, some, jax.nn.sigmoid, key=key if noisy else None, noisy=noisy)[1][-1]
        return np.percentile(last, [15, 50, 85], axis=0)

    right, given = [], [percentiles(net, 0)]
    for step, now in learn(net, seed, digits, 50000, rate, looks=250, noisy=noisy):
        right.append(percent_right(now, digits, "test"))
        given.append(percentiles(now, step))
    return {"kind": kind, "start": seed, "right": np.array(right), "given": np.array(given)}


followed = side_by_side(follow, [(kind, seed) for kind in KINDS for seed in STARTS])


def sooner(right, mark=95):
    """The first step at which so many in a hundred are right."""
    there = np.flatnonzero(np.asarray(right) >= mark)
    return 200 * (there[0] + 1) if len(there) else np.nan


def moved(given):
    """How far the middle and the spread of a sigmoid's inputs get over the whole of learning, on
    average over the layer's 100."""
    low, middle, high = given.transpose(1, 0, 2)
    return [float(np.ptp(one, axis=0).mean()) for one in (middle, high - low)]


runs = pd.DataFrame(
    [
        {
            "network": one["kind"],
            "start": one["start"],
            "steps to 95%": sooner(one["right"]),
            "right at the end": one["right"][-1],
            "middle moves": moved(one["given"])[0],
            "spread moves": moved(one["given"])[1],
        }
        for one in followed
    ]
)
on_average = runs.drop(columns="start").groupby("network", sort=False).mean()
on_average.round(2).reset_index()
