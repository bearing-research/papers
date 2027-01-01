# @name Columns that go together
# @timeout 3600
from sklearn.datasets import load_diabetes
from sklearn.ensemble import HistGradientBoostingRegressor

table, sick = load_diabetes(return_X_y=True, as_frame=True)
names = list(table.columns)
known = table.to_numpy()
forest = HistGradientBoostingRegressor(max_iter=60, max_leaf_nodes=8, random_state=0).fit(
    known, sick
)
average, spread = known.mean(axis=0), np.cov(known.T)
EVERY_SET = (np.arange(1024)[:, None] >> np.arange(10)) & 1


def both_ways(row, seed, draws=1000):
    """Shapley's values by the definition, where the columns that are not known are drawn to fit
    those that are, and as SHAP does it in practice, where they are drawn from any other row. To
    draw a fit, the table is taken to be bell-shaped, as Aas and others (2021) do."""
    draw = np.random.default_rng(seed)
    fresh = draw.multivariate_normal(average, spread, draws)
    fitting, any_row = [], []
    for one in EVERY_SET == 1:
        any_row.append(np.where(one, row, known))
        filled = np.where(one, row, fresh)
        if one.any() and not one.all():
            lean_on = np.linalg.solve(spread[np.ix_(one, one)], spread[np.ix_(one, ~one)])
            filled[:, ~one] += (row[one] - fresh[:, one]) @ lean_on
        fitting.append(filled)
    worth = {
        name: forest.predict(np.concatenate(parts)).reshape(1024, -1).mean(axis=1)
        for name, parts in (("by the definition", fitting), ("in practice", any_row))
    }
    return {name: exactly(lambda sets, w=w: w, 10) for name, w in worth.items()}


chosen = np.random.default_rng(3).choice(len(known), 40, replace=False)
both, again = (Parallel(4)(delayed(both_ways)(known[n], s) for n in chosen) for s in (0, 1))
defined, practised = (np.array([b[k] for b in both]) for k in both[0])
# How far two runs of the definition are apart, since its draws are made by chance. Credit that moves
# from one column to another is counted once.
twice = np.array([b["by the definition"] for b in again])
twice_apart = np.abs(defined - twice).sum() / np.abs(defined).sum() / 2
same_first = (np.abs(defined).argmax(axis=1) == np.abs(practised).argmax(axis=1)).mean()
apart = np.abs(defined - practised).sum() / np.abs(practised).sum() / 2
print(f"By luck of the draws alone, {100 * twice_apart:.0f}% of the credit would move.")
pd.DataFrame(
    {
        "column": names,
        "credit by the definition": np.abs(defined).mean(axis=0),
        "credit in practice": np.abs(practised).mean(axis=0),
    }
).round(1)
