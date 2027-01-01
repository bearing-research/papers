# @name Steady inputs, or something else?
# @timeout 3600
SLOW_RATE = 0.1 * KINDS["plain"][2]


def disturb(seed):
    """At the slow rate, where the normalized network is much the faster one: the same with noise
    put in right after the normalization. Gives when it is 95% right, how much is right at the
    end, and how far the middle of its sigmoids' inputs moves."""
    some = digits["choose"][0][:1000]
    net = start(seed, LAYERS, KINDS["plain"][1], True)
    right, middle = [], []
    for step, now in learn(net, seed, digits, 50000, SLOW_RATE, looks=250, noisy=True):
        key = jax.random.fold_in(jax.random.key(99), step)
        last = run(now, some, jax.nn.sigmoid, key=key, noisy=True)[1][-1]
        right.append(percent_right(now, digits, "test"))
        middle.append(np.median(last, axis=0))
    return sooner(right), right[-1], float(np.ptp(middle, axis=0).mean())


slow_noise = pd.DataFrame(
    side_by_side(disturb, [(seed,) for seed in STARTS]),
    columns=["steps to 95%", "right at the end", "middle moves"],
)
at_a_tenth = pd.DataFrame(
    [
        {"network, at a tenth of the rate": name} | dict(row)
        for name, row in (
            ("plain", on_average.loc["plain, a tenth of the rate", slow_noise.columns]),
            ("normalized", on_average.loc["normalized, a tenth", slow_noise.columns]),
            ("normalized, then disturbed", slow_noise.mean()),
        )
    ]
)
at_a_tenth.round(2)
