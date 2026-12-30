# @name Is it still useful?
# @fetch rg_file https://raw.githubusercontent.com/mfaruqui/eval-word-vectors/94b3dd9fdbac7ed08dbee7179cd5ee464acf0594/data/word-sim/EN-RG-65.txt
# @fetch ws_file https://raw.githubusercontent.com/mfaruqui/eval-word-vectors/94b3dd9fdbac7ed08dbee7179cd5ee464acf0594/data/word-sim/EN-WS-353-ALL.txt
# @fetch msr_file https://raw.githubusercontent.com/zhezhaoa/ngram2vec/e57c623a5dfe5df4ea0be3f04ad52045aaa6360f/testsets/analogy/msr.txt
from scipy.stats import spearmanr

LIKENESS_TESTS = {
    name: [line.lower().split() for line in path.read_text().splitlines()]
    for name, path in (("RG", rg_file), ("WS", ws_file))
}
msr = [("msr", *line.lower().split()) for line in msr_file.read_text().splitlines()]
FAMILY = [q for q in google if q[0] == "family"]
OTHERS = [q for q in google if q[0] != "family"]
ANALOGY_TESTS = {"MSR": msr, "Google, family": FAMILY, "Google, the rest": OTHERS}


def likeness_score(index, vectors, pairs):
    """Do pairs of words that people find alike have like vectors? 100 is the same order."""
    pairs = [(index[a], index[b], float(s)) for a, b, s in pairs if a in index and b in index]
    a, b, people = zip(*pairs, strict=True)
    alike = (vectors[list(a)] * vectors[list(b)]).sum(axis=1)
    return 100 * spearmanr(alike, people)[0]


def analogy_score(index, vectors, questions, block=1000):
    """% of a : b as c : ? answered right, never with one of the three words asked about."""
    asked = np.array(
        [[index[w] for w in q[1:]] for q in questions if all(w in index for w in q[1:])]
    )
    small, right = vectors.astype(np.float32), 0
    for at in range(0, len(asked), block):
        a, b, c, d = asked[at : at + block].T
        near = (small[b] - small[a] + small[c]) @ small.T
        for word in (a, b, c):
            near[np.arange(len(a)), word] = -np.inf
        right += (near.argmax(axis=1) == d).sum()
    return 100 * right / len(asked)


def usefulness(index, vectors):
    scores = {name: likeness_score(index, vectors, t) for name, t in LIKENESS_TESTS.items()}
    return scores | {name: analogy_score(index, vectors, t) for name, t in ANALOGY_TESTS.items()}


unequal = {name: hard_debias(*e, equal_pairs=[]) for name, e in original.items()}
useful = pd.DataFrame(
    [
        {"embedding": name, "fix": fix, **usefulness(original[name][0], v)}
        for name in original
        for fix, v in {**fixed[name], "hard, not equalized": unequal[name]}.items()
    ]
)


# If a question with a missing word counts as a miss, or as two words not alike at all:
def strict_scores(index, vectors):
    padded = np.vstack([vectors, np.zeros(vectors.shape[1])])
    scores = {}
    for name, pairs in LIKENESS_TESTS.items():
        known = {w: index.get(w, len(index)) for a, b, _ in pairs for w in (a, b)}
        scores[name] = likeness_score(known, padded, pairs)
    answered = sum(all(w in index for w in q[1:]) for q in msr) / len(msr)
    return scores | {"MSR": answered * analogy_score(index, vectors, msr)}


strict = strict_scores(*original[NEWS_NAME])
print("With missing words as misses:", ", ".join(f"{t} {s:.1f}" for t, s in strict.items()))
useful.round(1)
