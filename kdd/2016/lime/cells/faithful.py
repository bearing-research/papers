# @name Does an explanation find the words a model used?
# @timeout 1800
WIDTHS = [0.25, 0.5, 0.75, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]


def fit_parzen(make, x, y, words, seed=0):
    """Parzen's copy of a model: it learns the model's guesses on texts the model has not seen.
    Its width is the one that agrees best with the model on a fifth of the texts."""
    guesses = np.zeros(len(y), int)
    for part in np.array_split(np.random.default_rng(seed).permutation(len(y)), 5):
        rest = np.setdiff1d(np.arange(len(y)), part)
        guesses[part] = make(x[rest], y[rest], words)(x[part]) > 0.5
    held = np.random.default_rng(seed + 1).permutation(len(y))[: len(y) // 5]
    rest = np.setdiff1d(np.arange(len(y)), held)
    size = np.asarray(x.sum(axis=1)).ravel()
    far = size[held][:, None] + size[rest] - 2 * (x[held] @ x[rest].T).toarray()
    far -= far.min(axis=1, keepdims=True)

    def agrees(width):
        votes = np.exp(-0.5 * far / width**2)
        return np.mean((votes @ guesses[rest] > votes.sum(axis=1) / 2) == guesses[held])

    return Parzen(x, guesses, max(WIDTHS, key=agrees))


def recall(found, used):
    return np.isin(used, found).mean()


def make_simple(kind):
    def make(x, y, words):
        if kind == "sparse regression":
            return chance_of(sparse_regression(x, y))
        return chance_of(plain_tree(x, y))

    return make


def score_text(name, kind, i):
    """The share of the words the model used in one review that each explanation has."""
    x, used = reviews[name]["x_new"], gold[name, kind][i]
    words, count, model = x[i].indices, x.shape[1], chance_of(simple[name, kind])
    rng = np.random.default_rng(i)
    asked = ask_around(model, words, count, rng=rng)
    ten = fit_line(asked)[0]
    found = {
        "random": rng.permutation(words)[:10],
        "parzen": copies[name, kind].explain(words, count)[0],
        "greedy": greedy(model, words, count),
        "LIME": ten,
        "LIME, or all words if it has none": ten if len(ten) else words,
        "LIME, constant fitted": fit_line(asked, fit_constant=True)[0],
        "one word out": one_out(model, words, count)[0],
    }
    return {
        "reviews of": name,
        "model": kind,
        "review": i,
        "LIME has none": 100.0 * (len(ten) == 0),
    } | {k: 100 * recall(f, used) for k, f in found.items()}


copies = {
    (name, kind): fit_parzen(make_simple(kind), *(reviews[name][k] for k in ("x", "y", "words")))
    for name, kind in simple
}
jobs = [
    (*key, i)
    for key, used in gold.items()
    for i in range(len(used))
    if len(used[i]) and reviews[key[0]]["x_new"][i].nnz > 1
]
recalls = pd.DataFrame(side_by_side(lambda job: score_text(*job), jobs))
recalls.drop(columns="review").groupby(["reviews of", "model"], sort=False).mean().round(1)
