# @name Each at its best, from five new starts
# @timeout 3600
best = tried.loc[tried.groupby(["what", "rule"])["training loss"].idxmin()]
jobs = [
    (row["what"], row["rule"], row["beta 2"], row["step size"], seed, 50)
    for _, row in best.iterrows()
    for seed in range(5)
]
curves = {
    job[:2] + (job[4],): seen
    for job, seen in zip(jobs, side_by_side(try_digits, jobs), strict=True)
}


def ahead(curves, what, which, at=-1):
    """How far Adam's loss is above AMSGrad's from the same start, and the standard error."""
    away = [
        curves[what, "Adam", s][at, which] - curves[what, "AMSGrad", s][at, which]
        for w, rule, s in curves
        if (w, rule) == (what, "Adam")
    ]
    return float(np.mean(away)), float(np.std(away, ddof=1) / len(away) ** 0.5)


def compare(curves, chosen):
    rows = []
    for _, row in chosen.iterrows():
        last = np.array(
            [seen[-1] for (w, r, _), seen in curves.items() if (w, r) == (row["what"], row["rule"])]
        )
        rows.append(
            dict(row.drop("training loss"))
            | {"training loss": last[:, 0].mean(), "test loss": last[:, 1].mean()}
        )
    return pd.DataFrame(rows)


compare(curves, best).round(4)
