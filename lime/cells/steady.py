# @name Ask twice, get the same words?
# @timeout 1800
def shared_words(name, kind, i, samples):
    """How many of ten words two runs share, for the paper's LIME and with the constant fitted."""
    x, model = reviews[name]["x_new"], models[name, kind]
    asked = [
        ask_around(model, x[i].indices, x.shape[1], samples, np.random.default_rng([i, run]))
        for run in range(2)
    ]
    return [
        len(np.intersect1d(*(fit_line(a, fit_constant=fitted)[0] for a in asked)))
        for fitted in (False, True)
    ]


long_enough = {
    name: np.flatnonzero(np.asarray(reviews[name]["x_new"].sum(axis=1)).ravel() >= 20)
    for name in ("books", "DVDs")
}
jobs = [
    (name, kind, i, samples)
    for name, kind in models
    for i in np.random.default_rng(0).permutation(long_enough[name])[:50]
    for samples in (1000, 5000, 15_000)
]
found = side_by_side(lambda job: shared_words(*job), jobs)
steady = pd.DataFrame(jobs, columns=["reviews of", "model", "review", "samples"])
steady[["as in the paper", "constant fitted"]] = found
steady_table = steady.pivot_table(
    index=["reviews of", "model"],
    columns="samples",
    values=["as in the paper", "constant fitted"],
    sort=False,
).round(1)
steady_table.columns = [f"{how}, {samples:,}" for how, samples in steady_table.columns]
steady_table
