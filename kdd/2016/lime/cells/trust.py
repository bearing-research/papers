# @name Should this prediction be trusted?
# @timeout 3600
def explain_all(name, kind, i):
    """Every kind of explanation of one review, and the model's own answer."""
    x, model = reviews[name]["x_new"], models[name, kind]
    words, count, rng = x[i].indices, x.shape[1], np.random.default_rng(i)
    asked = ask_around(model, words, count, rng=rng)
    return {
        "chance": model(x[i])[0],
        "LIME": fit_line(asked),
        "LIME, constant fitted": fit_line(asked, fit_constant=True),
        "parzen": model_copies[name, kind].explain(words, count),
        "one word out": one_out(model, words, count),
        "greedy": greedy(model, words, count, until_it_flips=True),
        "random": rng.permutation(words)[:10],
    }


def score_trust(good, trusted):
    """F1 on the predictions that deserve trust, the share of the others that is turned down, and
    how often the user is right about any."""
    f1 = 200 * (good & trusted).sum() / (good.sum() + trusted.sum())
    return f1, 100 * (~trusted)[~good].mean(), 100 * (good == trusted).mean()


def simulate(name, kind, rounds=100, seed=0):
    """In each round a quarter of all words is not to be trusted. A prediction deserves trust if
    it stays the same without them. A user sees only the explanation."""
    x, model, known = reviews[name]["x_new"], models[name, kind], explained[name, kind]
    before = np.array([e["chance"] for e in known]) > 0.5
    out = []
    for r in range(rounds):
        rng = np.random.default_rng([seed, r])
        bad = np.zeros(x.shape[1], bool)
        bad[rng.permutation(len(bad))[: len(bad) // 4]] = True
        good = (model(x @ sparse.diags_array((~bad).astype(np.float32)).tocsr()) > 0.5) == before
        choices = {"trust everything": np.ones(len(good), bool)}
        for how in ("greedy", "random"):  # no weights, so one bad word is enough for mistrust
            choices[how] = np.array([not bad[e[how]].any() for e in known])
        for how in ("LIME", "LIME, constant fitted", "parzen", "one word out"):
            start = [
                c + w.sum() if how.startswith("LIME") else c for _, w, c in (e[how] for e in known)
            ]
            lost = [w[bad[found]].sum() for found, w, _ in (e[how] for e in known)]
            choices[how] = (np.array(start) - lost > 0.5) == (
                before if how != "parzen" else np.array(start) > 0.5
            )
        for how, trusted in choices.items():
            out.append((name, kind, r, how, *score_trust(good, trusted)))
    return out


model_copies = {
    key: fit_parzen(KINDS[key[1]], *(reviews[key[0]][k] for k in ("x", "y", "words")))
    for key in models
}
jobs = [(*key, i) for key in models for i in range(400)]
done = side_by_side(lambda job: explain_all(*job), jobs)
explained = {
    key: [e for job, e in zip(jobs, done, strict=True) if job[:2] == key] for key in models
}
trust = pd.DataFrame(
    [row for rows in side_by_side(lambda key: simulate(*key), list(models)) for row in rows],
    columns=["reviews of", "model", "round", "user", "F1", "caught, %", "right, %"],
)
trust.pivot_table(index=["reviews of", "model"], columns="user", values="F1", sort=False).round(1)
