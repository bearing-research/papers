# @name Man is to computer programmer as woman is to ...
def complete(index, vectors, words, a, b):
    """a is to each word as b is to what? The nearest word, and the nearest not asked about."""
    asked = np.array([index[w] for w in words])
    near = (vectors[asked] - vectors[index[a]] + vectors[index[b]]) @ vectors.T
    free = near.argmax(axis=1)
    near[:, [index[a], index[b]]] = -np.inf
    near[np.arange(len(asked)), asked] = -np.inf
    new = near.argmax(axis=1)
    spelled = np.array(list(index))
    return pd.DataFrame({"any word": spelled[free], "a new word": spelled[new]}, words)


# The title's word is added to the news embedding, then the fix is made again.
index, vectors = original[NEWS_NAME]
with_title = {**index, "computer_programmer": len(index)}, np.vstack([vectors, title_word])
questions = [
    ("man", "woman", ["computer_programmer", "doctor", "architect", "boss", "professor"]),
    ("he", "she", ["computer_programmer", "doctor", "architect", "boss", "professor"]),
]
title = []
for a, b, words in questions:
    trained = complete(*with_title, words, a, b)
    hard = complete(with_title[0], hard_debias(*with_title), words, a, b)
    title.append(trained.join(hard["a new word"].rename("a new word, debiased")))
    title[-1].insert(0, "asked", [f"{a} : {w} as {b} : ?" for w in words])
title = pd.concat(title)

# How often an occupation comes back as itself when no word is ruled out.
itself = {}
for name, (index, vectors) in original.items():
    jobs = [w for w in occupations.index if w in index]
    answers = complete(index, vectors, jobs, "he", "she")
    itself[name] = 100 * (answers["any word"] == jobs).mean()
    print(f"{name}: with any word allowed, {itself[name]:.0f}% of {len(jobs)} jobs give themselves")
title.reset_index(drop=True)
