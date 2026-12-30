# @name Which of two models is better?
# @timeout 3600
from joblib import Parallel, delayed

SEEN = [1, 2, 3, 5, 7, 10, 15, 20, 30]


def spoil(x, y, chances, rng):
    """Add ten artificial words, each in a given share of the bad and of the good reviews."""
    extra = np.zeros((len(y), 10), np.float32)
    for word in range(10):
        for kind, share in enumerate(chances):
            texts = np.flatnonzero(y == kind)
            extra[rng.permutation(texts)[: int(share * len(texts))], word] = 1
    return sparse.csr_matrix(sparse.hstack([x, sparse.csr_matrix(extra)], dtype=np.float32))


def two_models(d, rng, forests=50):
    """Two forests that are as right as each other on held-out reviews with the artificial words'
    false hint, while one is at least 5 points better on reviews without it."""
    while True:
        x, x_new = (
            spoil(d["x"], d["y"], (0.1, 0.2), rng),
            spoil(d["x_new"], d["y_new"], (0.1, 0.1), rng),
        )
        order = rng.permutation(len(d["y"]))
        old, held = order[320:], order[:320]
        pool = []
        for _ in range(forests):
            model = RandomForestClassifier(30, max_depth=5, random_state=int(rng.integers(2**31)))
            model.fit(x[old], d["y"][old])
            pool.append((model, model.score(x[held], d["y"][held]), model.score(x_new, d["y_new"])))
        for a in range(forests):
            for b in range(a):
                same = abs(pool[a][1] - pool[b][1]) <= 0.001
                if same and abs(pool[a][2] - pool[b][2]) >= 0.05:
                    return x[held], (pool[a], pool[b])


def pick(explained, count, how, rng):
    """Which reviews the user looks at: any, or those whose words cover the most ground."""
    if how == "random":
        return rng.permutation(len(explained))[:count]
    worth = {}
    for words, weights in explained:
        for w, v in zip(words, np.abs(weights), strict=True):
            worth[w] = worth.get(w, 0) + v
    worth, chosen, seen = {w: v**0.5 for w, v in worth.items()}, [], set()
    for _ in range(count):
        gains = [
            -1 if i in chosen else sum(worth[w] for w in words if w not in seen)
            for i, (words, _) in enumerate(explained)
        ]
        chosen.append(int(np.argmax(gains)))
        seen.update(explained[chosen[-1]][0])
    return np.array(chosen)


def mistrusted(explained, marked, start, weighted):
    """How many predictions the user would not trust, given the artificial words they saw."""
    if not weighted:
        return sum(np.isin(words, marked).any() for words, _ in explained)
    lost = np.array([weights[np.isin(words, marked)].sum() for words, weights in explained])
    return ((start > 0.5) != (start - lost > 0.5)).sum()


def one_pair(name, seed, samples=2000, repeats=10):
    """Simulated users each choose one of two models. 1 if it is the better one, 0.5 for a tie."""
    rng = np.random.default_rng([seed, len(name)])
    x, pair = two_models(reviews[name], rng)
    count, artificial = x.shape[1], np.arange(x.shape[1] - 10, x.shape[1])
    better = int(pair[1][2] > pair[0][2])
    seen = {"LIME": [], "greedy": []}
    for model, *_ in pair:
        chance = vote_of(model)
        lines = [lime(chance, t.indices, count, samples=samples, rng=rng) for t in x]
        start = np.array([c + w.sum() for _, w, c in lines])
        seen["LIME"].append(([(words, w) for words, w, _ in lines], start))
        found = [greedy(chance, t.indices, count, until_it_flips=True) for t in x]
        seen["greedy"].append(([(words, np.ones(len(words))) for words in found], None))

    def right(marks):
        return 0.5 if marks[0] == marks[1] else float(marks[better] < marks[1 - better])

    importance = [model.feature_importances_[artificial].sum() for model, *_ in pair]
    clean = x @ sparse.diags_array(np.arange(count) < count - 10, dtype=np.float32).tocsr()
    truth = [((m.predict(x) != m.predict(clean)).sum()) for m, *_ in pair]
    out = [
        (name, seed, "importances", "", 0, right(importance)),
        (name, seed, "the true count", "", 0, right(truth)),
    ]
    for how, both in seen.items():
        for way in ("submodular", "random"):
            answers = []
            for _ in range(repeats if way == "random" else 1):
                looks = [pick(e, max(SEEN), way, rng) for e, _ in both]
                if way == "random":
                    looks[1] = looks[0]  # the same reviews for both models
                answers.append(
                    [
                        right(
                            [
                                mistrusted(
                                    e, shown_words(e, look[:n], artificial), s, how == "LIME"
                                )
                                for (e, s), look in zip(both, looks, strict=True)
                            ]
                        )
                        for n in SEEN
                    ]
                )
            out += [
                (name, seed, how, way, n, r)
                for n, r in zip(SEEN, np.mean(answers, axis=0), strict=True)
            ]
    return out


def shown_words(explained, looked_at, artificial):
    """The artificial words in the explanations the user saw."""
    return np.intersect1d(np.concatenate([explained[i][0] for i in looked_at]), artificial)


PAIRS = 120
jobs = [(name, seed) for seed in range(PAIRS) for name in ("books", "DVDs")]
# In processes of their own, as small forests keep Python itself busy.
found = Parallel(n_jobs=os.cpu_count())(delayed(one_pair)(*job) for job in jobs)
choices = pd.DataFrame(
    [row for rows in found for row in rows],
    columns=["reviews of", "pair", "explanations", "picked", "seen", "right, %"],
)
choices["right, %"] *= 100
choices.pivot_table(
    index=["reviews of", "explanations", "picked"], columns="seen", values="right, %"
).round(0)
