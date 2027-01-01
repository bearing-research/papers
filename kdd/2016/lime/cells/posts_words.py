# @name What the newsgroup model goes by
# @timeout 1800
def words_that_count(name, how_many=60, k=6):
    """The words with the most weight in LIME's explanations of some later posts."""
    kit = judged[name]
    words = kit["counter"].get_feature_names_out()
    best = kit["model"].best_params_
    chance = support_vectors(kit["x"], labels(posts["train"]), words, best["C"], best["gamma"])
    texts = [t if name == "as they are" else body(t) for t in sum(posts["test"], [])]
    x = kit["counter"].transform(texts)
    size = np.asarray(x.sum(axis=1)).ravel()
    some = np.random.default_rng(0).permutation(np.flatnonzero((size >= 20) & (size <= 400)))
    lines = side_by_side(
        lambda i: lime(chance, x[i].indices, x.shape[1], k=k, samples=5000), some[:how_many]
    )
    weight = {}
    for found, w, _ in lines:
        for j, v in zip(found, w, strict=True):
            weight.setdefault(words[j], []).append(v)
    table = pd.DataFrame(
        [
            {
                "posts": name,
                "word": word,
                "in the explanation of, %": 100 * len(v) / how_many,
                "speaks for": "Christianity" if sum(v) > 0 else "atheism",
                "weight": np.abs(v).sum(),
            }
            for word, v in weight.items()
        ]
    )
    return table.sort_values("weight", ascending=False).head(10)


posts_words = pd.concat([words_that_count(name) for name in judged], ignore_index=True)
posts_words.round(1)
