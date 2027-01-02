# @name Two models that show their reasons
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier


def sparse_regression(x, y, most=10):
    """Logistic regression that uses at most ten words of any training text."""
    for strength in np.arange(0.1, 0, -0.01):
        model = LogisticRegression(l1_ratio=1, alpha=1 / strength, solver="newton-cd").fit(x, y)
        used = model.coef_[0] != 0
        if (x @ used.astype(np.float32)).max() <= most:
            return model
    raise ValueError("no strength leaves so few words")


def reasons(model, x):
    """For each text, the words in it that a simple model looked at."""
    if isinstance(model, LogisticRegression):
        looked = np.repeat(model.coef_ != 0, x.shape[0], axis=0)
    else:
        tree, looked = model.tree_, np.zeros(x.shape, bool)
        rows, nodes = model.decision_path(x).nonzero()
        inner = tree.children_left[nodes] != -1
        looked[rows[inner], tree.feature[nodes[inner]]] = True
    there = x.toarray() > 0
    return [np.flatnonzero(row) for row in looked & there]


def chance_of(model):
    return lambda x: model.predict_proba(x)[:, 1]


def plain_tree(x, y):
    return DecisionTreeClassifier(random_state=1).fit(x, y)


simple = {
    (name, kind): learn(d["x"], d["y"])
    for name, d in reviews.items()
    for kind, learn in (("sparse regression", sparse_regression), ("decision tree", plain_tree))
}
gold = {key: reasons(model, reviews[key[0]]["x_new"]) for key, model in simple.items()}
pd.DataFrame(
    [
        {
            "reviews of": name,
            "model": kind,
            "right on new, %": 100 * model.score(reviews[name]["x_new"], reviews[name]["y_new"]),
            "words it used in a review": np.mean([len(g) for g in gold[name, kind]]),
            "at most": max(len(g) for g in gold[name, kind]),
        }
        for (name, kind), model in simple.items()
    ]
).round(1)
