# @name What a score is worth
def first_listed(name, seed):
    x, odd = tables[name]
    score = isolation(x, seed)
    first, flagged = np.argsort(-score)[:100], score >= 0.6
    draw = np.random.default_rng(seed)
    turn, _ = np.linalg.qr(draw.normal(size=(x.shape[1], x.shape[1])))
    return {
        "table": name,
        "anomalies, %": 100 * odd.mean(),
        "anomalies in the first 100": odd[first].sum(),
        "scored 0.6 or more, %": 100 * flagged.mean(),
        "of these, anomalies, %": 100 * odd[flagged].mean() if flagged.any() else np.nan,
        "AUC": auc(score, odd),
        "AUC, columns mixed": auc(isolation(same_spread(x) @ turn, seed), odd),
    }


worth = pd.DataFrame(side_by_side(first_listed, [(name, s) for name in tables for s in SEEDS]))
worth = worth.groupby("table", sort=False).mean()
worth.round(2).reset_index()
