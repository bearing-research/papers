# @name The main claims, tested
NOTHING = ("", "not tested")
own = [*zip(claims["here"], claims["verdict"], strict=True)]
# Timings wander, so only a fifth less time or better counts as faster.
over_tree = timed["scikit-learn's, s"] <= 0.8 * timed["k-d tree, s"]
others = clean_loss.drop(["Http", "ForestCover"])
small_better, whole_better = (small_gain >= 0.01).sum(), (small_gain <= -0.01).sum()

MAIN = [
    (
        "It finds anomalies better than methods that go by distance, density or a random forest",
        "abstract; its table 3",
        own[0],
        (
            f"{len(more_compared)} other tables: better than "
            + ", ".join(f"{name} on {row['better on']:.0f}" for name, row in more_ahead.iterrows()),
            word(more_ahead["better on"] > more_ahead["of"] / 2),
        ),
    ),
    (
        "It is fast: its time grows in line with the rows, with no search for neighbors",
        "abstract, sections 4 to 6; its table 3",
        own[1],
        (
            f"clearly faster than a k-d tree on {over_tree.sum()} of {len(over_tree)} tables, both "
            "scikit-learn's",
            word([over_tree.sum() >= 5]),
        ),
    ),
    (
        "Few trees and small samples are enough",
        "sections 1, 5.1 and 5.2; its figures 5 and 6",
        own[2],
        NOTHING,
    ),
    (
        "Small samples do better than all the rows, since anomalies hide each other",
        "sections 1 and 3; its figure 4",
        own[3],
        (
            f"{len(small_gain)} real tables: small samples better on {small_better}, all rows "
            f"better on {whole_better}",
            word([small_better > whole_better]),
        ),
    ),
    (
        "It handles hundreds of irrelevant columns, picking columns by kurtosis",
        "section 5.3; its figure 7",
        own[4],
        (
            "noise with long tails: "
            + ", ".join(
                f"{name} {alone[name, 'none']:.2f} to {picked[name, 'long tails']:.2f}"
                for name in flat_distance.index
            ),
            word(lost[name, "long tails"] <= 0.05 for name in flat_distance.index),
        ),
    ),
    (
        "It works when it learns from ordinary rows alone",
        "abstract, section 5.4",
        own[5],
        (
            f"the other {len(others)} tables: at most 0.02 lower on {(others <= 0.02).sum()}",
            word([(others <= 0.02).sum() >= 6]),
        ),
    ),
]
main_claims = pd.DataFrame(
    [(claim, where, *here, *beyond) for claim, where, here, beyond in MAIN],
    columns=["main claim", "where", "on its own setup", "there", "beyond it", "beyond"],
)
main_claims
