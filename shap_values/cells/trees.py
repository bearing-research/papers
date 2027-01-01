# @name Two trees, and how near each method comes
# @timeout 3600
from joblib import Parallel, delayed
from sklearn.tree import DecisionTreeRegressor

RUNS = (200, 400, 600, 800, 1000)
ROWS, REPEATS = 20, 50


def grow(count, used, seed=0):
    """A tree taught on made-up rows. The answer depends on the first `used` columns, in pairs, so
    that what one of them adds depends on the others."""
    draw = np.random.default_rng(seed)
    x = draw.random((4000, count))
    some = x[:, :used]
    y = (some * np.roll(some, 1, axis=1) > 0.3) @ np.linspace(1, 2, used)
    tree = DecisionTreeRegressor(max_leaf_nodes=150 if used > 3 else 12, random_state=0).fit(x, y)
    return tree, x.mean(axis=0), draw.random((ROWS, count))


def game_of(tree, typical, row):
    """A feature that is not known has its average value, as in the paper's equation 12."""
    return lambda sets: tree.predict(np.where(sets == 1, row, typical))


def true_values(tree, typical, row):
    """Exact, over the columns that the tree looks at. The others get nothing."""
    seen = np.unique(tree.tree_.feature[tree.tree_.feature >= 0])

    def game(sets):
        whole = np.zeros((len(sets), len(row)), int)
        whole[:, seen] = sets
        return game_of(tree, typical, row)(whole)

    values = np.zeros(len(row))
    values[seen] = exactly(game, len(seen))
    return values


METHODS = {
    "Kernel SHAP": lambda *given: kernel_shap(*given, few=True),
    "Kernel SHAP, no lasso": kernel_shap,
    "Shapley sampling": by_sampling,
    "LIME": lime,
    "LIME, with the lasso": lambda *given: lime(*given, few=True),
}
TREES = {"all 10 columns": grow(10, 10), "3 of 100 columns": grow(100, 3)}


def one_row(name, number):
    tree, typical, rows = TREES[name]
    row = rows[number]
    true, game = true_values(tree, typical, row), game_of(tree, typical, row)
    draw = np.random.default_rng([number, len(row)])
    return [
        {
            "tree": name,
            "row": number,
            "method": method,
            "runs": runs,
            "error": np.mean(
                [np.abs(work(game, len(row), runs, draw) - true).sum() for _ in range(REPEATS)]
            ),
            "size": np.abs(true).sum(),
        }
        for method, work in METHODS.items()
        for runs in RUNS
    ]


parts = Parallel(4)(delayed(one_row)(name, row) for name in TREES for row in range(ROWS))
errors = pd.DataFrame([line for part in parts for line in part])
# The error as a share of all the credit that there is to give.
near = errors.groupby(["tree", "method", "runs"], sort=False)[["error", "size"]].mean()
near = 100 * near["error"] / near["size"]
near.unstack("runs").round(1).reset_index()
