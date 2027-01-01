# @name Photos, with a smaller network than the paper's
# @timeout 7200
photo_best = photo_tried.loc[photo_tried.groupby("rule")["training loss"].idxmin()]
photo_jobs = [
    ("photos", row["rule"], row["beta 2"], row["step size"], seed, 20)
    for _, row in photo_best.iterrows()
    for seed in range(4)
]
photo_curves = {
    job[:2] + (job[4],): seen
    for job, seen in zip(photo_jobs, side_by_side(try_photos, photo_jobs), strict=True)
}
compare(photo_curves, photo_best).round(4)
