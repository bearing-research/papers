# @name How many rows a tree, and how many trees
SIZES = [2**power for power in range(1, 16)]
FORESTS = [1, 2, 5, 10, 20, 50, 100, 200, 500]


def fewer_to_score(table, odd, ordinary=50_000):
    """All anomalies and some of the other rows: the area under the curve needs no more."""
    draw = np.random.default_rng(0)
    others = np.flatnonzero(~odd)
    chosen = draw.choice(others, min(ordinary, len(others)), replace=False)
    kept = np.concatenate([np.flatnonzero(odd), chosen])
    return table[kept], odd[kept]


def at_size(name, seed, rows, trees):
    x, odd = tables[name]
    seen, seen_odd = fewer_to_score(x, odd)
    return auc(library(seen, seed, x, rows, trees), seen_odd)


def swept(names, sizes, forests):
    jobs = [(n, s, r, t) for n in names for r in sizes for t in forests for s in SEEDS]
    found = pd.DataFrame(jobs, columns=["table", "seed", "rows a tree", "trees"])
    found["AUC"] = side_by_side(at_size, jobs)
    return found.groupby(["table", "rows a tree", "trees"])["AUC"].mean()


by_rows = swept(["Http", "ForestCover"], SIZES, [TREES]).droplevel("trees").unstack("table")
by_trees = swept(["Satellite", "ForestCover"], [ROWS], FORESTS).droplevel("rows a tree")
by_trees = by_trees.unstack("table")
by_rows.round(3).reset_index()
