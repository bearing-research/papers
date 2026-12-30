# @name How many are stereotypes, by the paper's ratings
def count_rated(best, column="stereotype", votes=(5, 6)):
    """The rated pairs that at least so many of ten people said yes to."""
    return pd.DataFrame(
        {
            f"{column}, {v} or more of ten": best[best[column] >= v].groupby("fix").size()
            for v in votes
        }
    )


counts = count_rated(best).join(count_rated(best, "appropriate"))
counts.insert(0, "rated", best.groupby("fix")["stereotype"].count())
# How many of the 150 still point along she - he, at least as well as the last did before.
last = best.loc[best["fix"] == "as trained", "score"].min()
counts["point along she - he"] = best[best["score"] >= last].groupby("fix").size()
# Pairs such as mother : father were given to the hard fix, which makes them perfect.
given = {frozenset(p) for p in EQUAL_PAIRS}
best["given"] = [frozenset(p) in given for p in zip(best["she"], best["he"], strict=True)]
counts["given to the hard fix"] = best.groupby("fix")["given"].sum()
# The list is filled anew after a fix, so a count can stay while the pairs change.
proper = best[best["appropriate"] >= 6]
was_proper = proper[proper["fix"] == "as trained"][["she", "he"]]
counts["appropriate (6+) and there as trained"] = (
    proper.merge(was_proper, on=["she", "he"]).groupby("fix").size()
)
counts = counts.reindex(["as trained", "soft", "hard"])
counts.reset_index()
