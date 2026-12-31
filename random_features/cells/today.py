# @name Against what people use today
# @timeout 3600
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.kernel_approximation import Nystroem


def by_trees(name):
    """Boosted trees of three sizes, each growing for as long as a tenth of the rows, held back,
    improves. The size that does best on that tenth is used."""
    x, y, new_x, new_y = DATA[name]
    kind = HistGradientBoostingClassifier if name in YES_OR_NO else HistGradientBoostingRegressor
    how = {"learning_rate": 0.2, "max_iter": 500, "early_stopping": True, "random_state": 0}
    tried = [kind(max_leaf_nodes=size, **how).fit(x, y) for size in (31, 127, 511)]
    trees = max(tried, key=lambda one: one.validation_score_.max())
    return error(name, trees.predict(new_x), new_y)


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


def by_average(name):
    """One and the same answer for every new row: the average of the known ones."""
    _, y, _, new_y = DATA[name]
    return error(name, np.full(len(new_y), y.mean()), new_y)


errors = table.pivot(index="data", columns="machine", values="error").loc[list(DATA)]
ours = errors[["waves", "grids"]].min(axis=1)
ours["forests"] = forests["error"].min()
today = pd.DataFrame(
    {
        "always the average": [by_average(name) for name in DATA],
        "waves": errors["waves"],
        "as many known rows": [by_known_rows(name) for name in DATA],
        "best random features, all rows": ours,
        "boosted trees, all rows": [by_trees(name) for name in DATA],
    }
)
today.reset_index().round(2)
