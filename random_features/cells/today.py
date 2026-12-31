# @name Against what people use today
# @timeout 3600
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.kernel_approximation import Nystroem


def by_trees(name):
    """Boosted trees as they come, but free to grow for longer while a tenth held back improves."""
    x, y, new_x, new_y = DATA[name]
    kind = HistGradientBoostingClassifier if name in YES_OR_NO else HistGradientBoostingRegressor
    trees = kind(max_iter=2000, early_stopping=True, random_state=0)
    return error(name, trees.fit(x, y).predict(new_x), new_y)


def by_known_rows(name):
    """As many features as the waves have, but made from rows of the data: how close is this row to
    each of those? Known as the Nystroem method."""
    x, y, new_x, new_y = DATA[name]
    if name == "forests":
        x, y = x[:ROWS], y[:ROWS]
    setting = best[name, "exact, gaussian"]
    close = Nystroem(gamma=setting["width"], n_components=COUNT[name][0], random_state=0)
    seen = close.fit_transform(x)
    bend = seen.T @ seen + setting["hold"] * np.eye(seen.shape[1])
    weights = cho_solve(cho_factor(bend), seen.T @ (y - y.mean()))
    return error(name, y.mean() + close.transform(new_x) @ weights, new_y)


errors = table.pivot(index="data", columns="machine", values="error").loc[list(DATA)]
ours = errors[["waves", "grids"]].min(axis=1)
ours["forests"] = forests["error"].min()
today = pd.DataFrame(
    {
        "waves": errors["waves"],
        "as many known rows": [by_known_rows(name) for name in DATA],
        "best random features, all rows": ours,
        "boosted trees, all rows": [by_trees(name) for name in DATA],
    }
)
today.reset_index().round(2)
