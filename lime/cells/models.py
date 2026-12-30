# @name Four models to explain
# @timeout 1800
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict
from sklearn.svm import SVC


def overlap(x, texts):
    """How many words each new text shares with each known one."""
    columns = np.unique(x.indices)
    return x[:, columns].toarray() @ texts[:, columns].toarray().T


def regression(x, y, words):
    return chance_of(LogisticRegression().fit(x, y))


def neighbors(x, y, words, k=5):
    """The share of good ones among the five nearest reviews."""
    size = np.asarray(x.sum(axis=1)).ravel()

    def chance(new):
        far = size - 2 * overlap(new, x)  # and the new text's own size, the same for all
        return y[np.argpartition(far, k, axis=1)[:, :k]].mean(axis=1)

    return chance


def support_vectors(x, y, words, strength=10, width=0.001):
    """An SVM with an RBF kernel. A curve turns its score into a chance, as scikit-learn did."""
    machine = SVC(C=strength, gamma=width)
    scores = cross_val_predict(machine, x, y, cv=5, method="decision_function")
    curve = LogisticRegression(alpha=0).fit(scores[:, None], y)
    machine.fit(x, y)
    texts, size = x[machine.support_], np.asarray(x[machine.support_].sum(axis=1)).ravel()
    pull = machine.dual_coef_.toarray().ravel().astype(np.float32)

    def chance(new):
        far = np.asarray(new.sum(axis=1)) + size - 2 * overlap(new, texts)
        score = np.exp(-width * far) @ pull + machine.intercept_
        return curve.predict_proba(score[:, None])[:, 1]

    return chance


def vote_of(model):
    """A forest's chance: the mean of its trees. The same as `predict_proba`, with less around it,
    as LIME asks a million times."""
    trees = [tree.tree_ for tree in model.estimators_]
    return lambda x: sum(tree.predict(x)[:, 1] for tree in trees) / len(trees)


def forest(x, y, words, trees=1000):
    """A random forest on the mean of the words' vectors, which no one can read."""
    table = np.array([VECTORS.get(w, np.zeros(300, "<f4")) for w in words])
    known = np.array([w in VECTORS for w in words], np.float32)

    def mean(x):
        return (x @ table) / np.maximum(x @ known, 1)[:, None]

    model = RandomForestClassifier(trees, class_weight="balanced_subsample", random_state=1)
    model.fit(mean(x), y)
    vote = vote_of(model)
    return lambda new: vote(mean(new))


KINDS = {
    "regression": regression,
    "neighbors": neighbors,
    "forest": forest,
    "SVM": support_vectors,
}
models = {
    (name, kind): make(reviews[name]["x"], reviews[name]["y"], reviews[name]["words"])
    for name in ("books", "DVDs")
    for kind, make in KINDS.items()
}
