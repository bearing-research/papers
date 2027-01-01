# @name The same as scikit-learn's?
def both(table, odd, seed):
    return isolation(table, seed), library(table, seed)


check = side_by_side(both, [(*tables["Annthyroid"], seed) for seed in SEEDS])
mine, theirs = (np.mean([pair[i] for pair in check], axis=0) for i in range(2))
pd.DataFrame(
    {
        "Annthyroid, ten forests": ["written above", "scikit-learn"],
        "average score": [mine.mean(), theirs.mean()],
        "AUC": [auc(mine, tables["Annthyroid"][1]), auc(theirs, tables["Annthyroid"][1])],
        "agreement of the scores": [np.corrcoef(mine, theirs)[0, 1]] * 2,
    }
).round(3)
