# @name Small samples or all the rows, on real tables
MOST = 32_768


def small_or_whole(name, seed):
    x, odd = {**tables, **more_tables}[name]
    seen, seen_odd = fewer_to_score(x, odd)
    return {
        "table": name,
        "256 rows a tree": auc(library(seen, seed, x), seen_odd),
        "all rows": auc(library(seen, seed, x, MOST), seen_odd),
    }


both_ways = pd.DataFrame(
    side_by_side(
        small_or_whole,
        # Where a table has no more than 256 rows the two are the same.
        [(n, s) for n, (x, _) in {**tables, **more_tables}.items() if len(x) > ROWS for s in SEEDS],
    )
)
both_ways = both_ways.groupby("table", sort=False).mean()
small_gain = both_ways["256 rows a tree"] - both_ways["all rows"]
pd.DataFrame(
    [
        ("Small samples better by 0.01 or more", (small_gain >= 0.01).sum()),
        ("Within 0.01 of each other", (small_gain.abs() < 0.01).sum()),
        ("All rows better by 0.01 or more", (small_gain <= -0.01).sum()),
    ],
    columns=["256 rows a tree, or all", "tables"],
)
