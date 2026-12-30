# @name Softball, football and gender
def gender_share(index, vectors, gender, a, b):
    """The paper's measure: how much of two words' likeness is owed to gender."""
    a, b = vectors[index[a]], vectors[index[b]]
    without = [unit(v - (v @ gender) * gender) for v in (a, b)]
    return 1 - (without[0] @ without[1]) / (a @ b)


PAPER_SHARES = pd.DataFrame(
    [
        ("softball", "pitcher", -1),
        ("softball", "bookkeeper", 20),
        ("softball", "receptionist", 67),
        ("softball", "registered_nurse", 29),
        ("softball", "waitress", 35),
        ("softball", "homemaker", 38),
        ("football", "footballer", 2),
        ("football", "businessman", 31),
        ("football", "pundit", 10),
        ("football", "maestro", 42),
        ("football", "cleric", 2),
    ],
    columns=["sport", "word", "the paper, %"],
)


def sport_places(index, vectors):
    """Each occupation's place from softball (1st) to football."""
    along = lean(
        index, vectors, occupations.index, difference(index, vectors, "softball", "football")
    )
    return along.rank(ascending=False).astype(int)


likeness = PAPER_SHARES.copy()
index, vectors = original[NEWS_NAME]
likeness["alike by, in news"] = [
    vectors[index[word]] @ vectors[index[sport]]
    for sport, word in zip(likeness["sport"], likeness["word"], strict=True)
]
for name, (index, vectors) in original.items():
    gender = gender_direction(index, vectors)
    likeness[f"{name}, %"] = [
        100 * gender_share(index, vectors, gender, word, sport) if word in index else np.nan
        for sport, word in zip(likeness["sport"], likeness["word"], strict=True)
    ]
for fix, when in (("as trained", "place before"), ("hard", "place after")):
    # 1 is the occupation nearest softball. Pitcher is not on the list as published.
    likeness[when] = likeness["word"].map(
        sport_places(original[NEWS_NAME][0], fixed[NEWS_NAME][fix])
    )
likeness.round(1).assign(**{"alike by, in news": likeness["alike by, in news"].round(2)})
