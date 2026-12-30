# @name Learning from ordinary rows alone
def taught(name, seed):
    """Half of the table to learn from, with its anomalies or without them, half to score."""
    x, odd = tables[name]
    half = np.random.default_rng(seed).random(len(x)) < 0.5
    seen, seen_odd = x[~half], odd[~half]
    return {
        "table": name,
        "with anomalies": auc(library(seen, seed, x[half]), seen_odd),
        "without": auc(library(seen, seed, x[half & ~odd]), seen_odd),
        "without, 8,192 rows a tree": auc(library(seen, seed, x[half & ~odd], 8192), seen_odd),
    }


clean = pd.DataFrame(side_by_side(taught, [(name, seed) for name in tables for seed in SEEDS]))
clean = clean.groupby("table", sort=False).mean()
clean.round(4).reset_index()
