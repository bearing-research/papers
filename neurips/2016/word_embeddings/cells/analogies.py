# @name The 150 best pairs like she : he
def closest_pairs(vectors, apart=1.0, block=2000):
    """All pairs of words no further than this from each other."""
    small, first, second = vectors.astype(np.float32), [], []
    for at in range(0, len(small), block):
        a, b = np.nonzero(small[at : at + block] @ small.T >= 1 - apart**2 / 2)
        a += at
        first.append(a[a < b])
        second.append(b[a < b])
    return np.concatenate(first), np.concatenate(second)


def best_analogies(index, vectors, a="she", b="he", top=150):
    """The pairs x : y whose difference points most like a - b, no word twice on one side."""
    x, y = closest_pairs(vectors)
    score = np.einsum("ij,j->i", unit(vectors[x] - vectors[y]), difference(index, vectors, a, b))
    words, left, right, out = list(index), set(), set(), []
    for i in np.argsort(-np.abs(score), kind="stable"):
        one, other = (x[i], y[i]) if score[i] > 0 else (y[i], x[i])
        if one not in left and other not in right:
            left.add(one)
            right.add(other)
            out.append((words[one], words[other], abs(score[i])))
            if len(out) == top:
                break
    return pd.DataFrame(out, columns=[a, b, "score"])


index = original[NEWS_NAME][0]
best = pd.concat(
    {fix: best_analogies(index, v) for fix, v in fixed[NEWS_NAME].items()}, names=["fix", "rank"]
).reset_index()
best["rank"] += 1
ratings = rated.drop_duplicates(["she", "he"]).drop(columns="list")
best = best.merge(ratings, on=["she", "he"], how="left")
# How many of the pairs printed in the paper's two lists this finds.
found = {
    fix: len(best[best["fix"] == fix].merge(rated[rated["list"] == when], on=["she", "he"]))
    for fix, when in (("as trained", "before"), ("hard", "after"))
}
print(f"Of the {len(rated) // 2} pairs in each of the paper's lists, this finds {found}")
best[(best["fix"] == "as trained") & (best["stereotype"] >= 8)].round(3)
