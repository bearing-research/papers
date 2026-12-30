# @name What the paper says, checked
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    if not marks:
        raise ValueError("nothing was checked")
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


def wins(rival, names):
    """On how many of these tables the forest does at least as well."""
    names = [name for name in names if pd.notna(compared.loc[name, rival])]
    return sum(compared.loc[names, "isolation forest"] >= compared.loc[names, rival]), len(names)


by_distance, by_density = wins("distance", large), wins("LOF", compared.index)
by_forest = wins("random forest", compared.index)
over_pairs = timed["every pair of rows, s"] / timed["isolation forest, s"]
more_trees = by_trees.loc[500, "Satellite"] - by_trees.loc[TREES, "Satellite"]
http_drop = by_rows["Http"].max() - by_rows.loc[128:, "Http"].min()
cover_drop = by_rows["ForestCover"].max() - by_rows.loc[512:, "ForestCover"].min()
crowd_gain = crowded["128 rows a tree"] - crowded["all rows"]
picked, alone = noisy["... picking columns"], noisy["isolation forest"]
lost = {
    (name, kind): alone[name, "none"] - picked[name, kind]
    for name in ("Mammography", "Annthyroid")
    for kind in ("flat", "long tails")
}
flat_distance = noisy["distance"].xs("flat", level="noise")
clean_loss = clean["with anomalies"] - clean["without"]

claims = pd.DataFrame(
    [
        (
            "It finds anomalies better than ORCA on every table over 1,000 rows, than LOF on 7 of "
            "8 and than a random forest on 4 of 4",
            f"better than distance on {by_distance[0]} of {by_distance[1]}, than LOF on "
            f"{by_density[0]} of {by_density[1]}, than a random forest on {by_forest[0]} of "
            f"{by_forest[1]}",
            word([by_distance[0] >= 6, by_density[0] >= 6, by_forest[0] >= 2]),
        ),
        (
            "Its time grows in line with the rows, and is far below ORCA's: 16 seconds and 9,487 "
            "on Http",
            f"time grows as rows to the power {power:.2f}; every pair of rows takes "
            f"{over_pairs.min():.1f} to {over_pairs.max():.0f} times as long",
            word([power <= 1.15, over_pairs.min() > 1]),
        ),
        (
            "Few trees and small samples are enough: Http is at its best from 128 rows a tree, "
            "ForestCover from 512",
            f"500 trees, not 100: {more_trees:+.3f} on Satellite; from there on at most "
            f"{http_drop:.3f} below the best on Http and {cover_drop:.3f} on ForestCover",
            word([abs(more_trees) <= 0.01, http_drop <= 0.01, cover_drop <= 0.05]),
        ),
        (
            "Small samples do better, since anomalies hide in a crowd: 0.91 with 128 rows a tree "
            "and 0.67 with all 4,096",
            "with all rows "
            + ", ".join(
                f"{row['all rows']:.2f} (crowds {width:g} as wide as the cloud)"
                for (width, _), row in crowded.iterrows()
            ),
            word(crowd_gain >= 0.10),
        ),
        (
            "It handles 506 columns of noise if each tree picks columns by kurtosis; ORCA falls to "
            "about 0.5",
            ", ".join(
                f"{name} {alone[name, 'none']:.2f} to {picked[name, 'flat']:.2f} (distance "
                f"{flat_distance[name]:.2f})"
                for name in flat_distance.index
            ),
            word(
                [lost[name, "flat"] <= 0.05 for name in flat_distance.index]
                + [value <= 0.60 for value in flat_distance]
            ),
        ),
        (
            "It works when it learns from ordinary rows alone: Http 0.9997 to 0.9919, ForestCover "
            "0.8817 to 0.8802",
            ", ".join(
                f"{name} {clean.loc[name, 'with anomalies']:.4f} to "
                f"{clean.loc[name, 'without']:.4f}"
                for name in ("Http", "ForestCover")
            ),
            word(clean_loss[["Http", "ForestCover"]] <= 0.02),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
