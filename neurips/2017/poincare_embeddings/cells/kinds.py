# @name How much is one word a kind of another?
# @fetch pairs_file https://raw.githubusercontent.com/facebookresearch/hypernymysuite/6891e0eb14edc1abcaa613cadd44a41f5811fae4/data/hyperlex_rnd.tsv
# HyperLex: 2,163 pairs of nouns, each marked by people for how much the first is a kind of the
# second. The paper's score takes the distance, and punishes it when the second lies farther out
# than the first. A word with several meanings stands for the two that lie nearest each other; the
# paper does not say what it does there.
PUNISHED = 1000
people = pd.read_csv(pairs_file, sep="\t")
people = people[people["pos"] == "N"].reset_index(drop=True)
meanings = {}
for number, some in enumerate(words):
    for one in some:
        meanings.setdefault(one, []).append(number)


def together(one, other):
    """Rank correlation."""
    return pd.Series(one).rank().corr(pd.Series(other).rank())


def kind_score(space, first, second):
    places, shift = noun_places[space, 5]
    kind = SPACES[space][0]
    options = [
        (apart(kind, places[u], places[v], shift), u, v)
        for u in meanings[first]
        for v in meanings[second]
    ]
    far, u, v = min(options)
    lower = np.linalg.norm(places[v]) - np.linalg.norm(places[u])
    return -(1 + PUNISHED * lower) * (far if kind == BALL else np.sqrt(far))


known_pairs = people[people["word1"].isin(meanings) & people["word2"].isin(meanings)]
rows = []
below = np.bincount(links[:, 1], minlength=len(words))
some_below = below > 0
for space in ("ball", "flat, kept in", "flat, free"):
    scores = [kind_score(space, *pair) for pair in zip(known_pairs["word1"], known_pairs["word2"])]
    agree = together(scores, known_pairs["score"].to_numpy())
    places = noun_places[space, 5][0]
    deep = together(np.linalg.norm(places, axis=1), depth)
    broad = -together(np.linalg.norm(places[some_below], axis=1), below[some_below])
    rows.append((space, agree, deep, broad))
at_rim = (np.linalg.norm(noun_places["ball", 5][0], axis=1) > 1 - 1.5 * (1 - RIM)).mean()
print(f"{at_rim:.0%} of the nouns in the ball lie against its rim, as far out as they may go")
print(f"{len(known_pairs):,} of {len(people):,} pairs have both words in WordNet")
kind_table = pd.DataFrame(
    rows,
    columns=[
        "space",
        "agrees with people",
        "distance from the middle goes with depth",
        "the more nouns below, the nearer the middle",
    ],
)
kind_table
