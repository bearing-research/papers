# @name Which way a word leans
def difference(index, vectors, a, b):
    """The direction from b to a, of length 1."""
    return unit(vectors[index[a]] - vectors[index[b]])


def shares(rows):
    """How the length of some vectors splits over its main directions, the largest first."""
    squares = np.linalg.svd(unit(rows), compute_uv=False) ** 2
    return squares / squares.sum()


def gender_direction(index, vectors, pairs=PAIRS):
    """The paper's: the one direction that fits the differences of its ten pairs best."""
    rows = np.array([vectors[index[a]] - vectors[index[b]] for a, b in pairs])
    main = np.linalg.svd(rows, full_matrices=False)[2][0]
    return main * np.sign(rows.sum(axis=0) @ main)  # she is up


def lean(index, vectors, words, direction):
    """How far each word leans that way, from -1 to 1. Words the embedding lacks are left out."""
    words = [w for w in words if w in index]
    return pd.Series(vectors[[index[w] for w in words]] @ direction, index=words)


leans = pd.DataFrame(
    {
        name: lean(index, vectors, occupations.index, difference(index, vectors, "she", "he"))
        for name, (index, vectors) in original.items()
    }
).join(occupations)
# Fewer than five of ten people said these are for women, or for men, by definition.
neutral_jobs = leans[leans["by definition"].abs() < 0.5]
agreement = pd.DataFrame(
    [
        {
            "embedding": name,
            "occupations": some[name].count(),
            "which": which,
            "agrees with people (rank correlation)": some[name].corr(
                some["stereotype"], method="spearman"
            ),
        }
        for name in original
        for which, some in (("all", leans), ("not gendered by definition", neutral_jobs))
    ]
)
between = leans[NEWS_NAME].corr(leans[WEB_NAME], method="spearman")
print(f"The two embeddings agree with each other by {between:.2f}")
agreement.round(3)
