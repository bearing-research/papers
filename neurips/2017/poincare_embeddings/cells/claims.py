# @name What the paper says, checked
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    if not marks:
        raise ValueError("nothing was checked")
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


maps = noun_runs.set_index(["space", "dimensions"])["MAP"]
link_maps = link_runs.set_index(["space", "dimensions"])["MAP"]
small_maps = mammal_best.set_index(["space", "dimensions"])["MAP"]
kinds = kind_table.set_index("space")
agreed = kinds["agrees with people"]
deep = kinds["distance from the middle goes with depth"]
FEW = (5, 10)


def side_by_side(table, one, other, dimensions=FEW):
    return ", ".join(f"{table[one, n]:.3f} and {table[other, n]:.3f} at {n}" for n in dimensions)


claims = pd.DataFrame(
    [
        (
            "In few dimensions it rebuilds the noun tree far better than flat space",
            f"all nouns, MAP of the ball and of flat space kept in: "
            f"{side_by_side(maps, 'ball', 'flat, kept in')}",
            word(maps["ball", n] >= 2 * maps["flat, kept in", n] for n in FEW),
        ),
        (
            "With 5 dimensions it beats flat space with 200",
            f"all nouns: {maps['ball', 5]:.3f} and {maps['flat, kept in', 200]:.3f}",
            word([maps["ball", 5] > maps["flat, kept in", 200]]),
        ),
        (
            "It reaches a MAP of about 0.8 with 5 dimensions",
            f"all nouns, {RUNS['ball', 5]:,} rounds, 0.75 is asked for: {maps['ball', 5]:.3f}",
            word([maps["ball", 5] >= 0.75]),
        ),
        (
            "It foretells links left out better than flat space",
            f"MAP of the ball and of flat space kept in: "
            f"{side_by_side(link_maps, 'ball', 'flat, kept in')}",
            word(link_maps["ball", n] >= 1.5 * link_maps["flat, kept in", n] for n in FEW),
        ),
        (
            "General words end up near the middle and special ones at the rim",
            f"distance from the middle and depth in the tree: rank correlation {deep['ball']:.2f}",
            word([deep["ball"] >= 0.5]),
        ),
        (
            "It tells how far one word is a kind of another better than flat space",
            f"HyperLex: rank correlation {agreed['ball']:.3f} and {agreed['flat, kept in']:.3f}",
            word([agreed["ball"] >= agreed["flat, kept in"] + 0.05, agreed["ball"] >= 0.45]),
        ),
        (
            "It beats flat space on networks of authors, in few dimensions",
            "the networks were not looked at",
            "not tested",
        ),
        (
            "It beats a flat space with a shift as well",
            f"all nouns, MAP: {side_by_side(maps, 'ball', 'flat with a shift')}",
            word(maps["ball", n] > maps["flat with a shift", n] for n in FEW),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
