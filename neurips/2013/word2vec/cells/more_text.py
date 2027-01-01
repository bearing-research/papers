# @name Does more text help?
# @timeout 3600
def from_part(way, part):
    """Learn from the first part of the text alone, with its own words and counts, and score it on
    all the questions. One with a word that this part has fewer than five times is wrong."""
    text = renumbered(plain.row[: len(plain.row) // part], plain.words)
    number = {word: n for n, word in enumerate(text.words)}
    here = np.array([number.get(word, -1) for word in plain.words])[asked]
    known, right = (here >= 0).all(axis=1), np.zeros(len(asked), bool)
    right[known] = answers(learn(way, text), here[known])
    return text.counts.sum() / 1e6, right


growth = []
for name in ("5 false words", "tree"):
    for part in (8, 4, 2):
        words, right = from_part(WAYS[name], part)
        growth.append({"words, millions": round(words, 1), "way": name, "all": 100 * right.mean()})
    whole = {"words, millions": round(plain.counts.sum() / 1e6, 1), "way": name}
    growth.append(whole | {"all": 100 * rights[name, True, 0].mean()})
growth = pd.DataFrame(growth)
growth.pivot(index="words, millions", columns="way", values="all").reset_index().round(1)
