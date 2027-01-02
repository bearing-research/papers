# @name What the paper says, checked
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    if not marks:
        raise ValueError("nothing was checked")
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


hits = by_size.pivot_table(index="way", columns="factors", values="hits")
by_layer = layer_table.set_index(["factors", "layers", "bends"])["hits"]
by_fame = results["popular films", 0][0]
four = [[by_layer[f, n, True] for n in range(1, 5)] for f in (16, 32)]
many_unseen = unseen_table.set_index("unseen")["hits"]
favorite = int(many_unseen.idxmax())


def at_each(way):
    return ", ".join(f"{hits.loc[way, f]:.3f}" for f in FACTORS)


claims = pd.DataFrame(
    [
        (
            "The joined network beats the best earlier methods",
            "hits with 8, 16, 32, 64 factors: "
            + "; ".join(f"{way} {at_each(way)}" for way in ("NeuMF", "eALS", "BPR")),
            word(
                hits.loc["NeuMF", f] >= hits.loc[way, f] + 0.01
                for f in FACTORS
                for way in ("BPR", "eALS")
            ),
        ),
        (
            "Its simpler half already beats BPR, the same model with another loss",
            f"GMF {at_each('GMF')}; BPR {at_each('BPR')}",
            word(hits.loc["GMF", f] > hits.loc["BPR", f] for f in FACTORS),
        ),
        (
            "Starting it from its two halves, learned first, helps",
            f"from the halves {at_each('NeuMF')}; from scratch {at_each('NeuMF from scratch')}",
            word([sum(hits.loc["NeuMF"] > hits.loc["NeuMF from scratch"]) >= 3]),
        ),
        (
            "More layers help",
            "hits with one to four layers: "
            + "; ".join(
                ", ".join(f"{h:.3f}" for h in some) + f" ({f} factors)"
                for f, some in zip((16, 32), four, strict=True)
            ),
            word(
                all(a < b for a, b in zip(some[:-1], some[1:])) and some[-1] - some[0] >= 0.005
                for some in four
            ),
        ),
        (
            "Without a layer between, person and film joined learn nothing beyond popularity",
            f"hits {by_layer[16, 0, True]:.3f} and {by_layer[32, 0, True]:.3f}, popularity {by_fame:.3f}",
            word(abs(by_layer[f, 0, True] - by_fame) <= 0.01 for f in (16, 32)),
        ),
        (
            "The layers have to bend",
            "three layers, bent and straight: "
            + "; ".join(
                f"{by_layer[f, 3, True]:.3f} and {by_layer[f, 3, False]:.3f} ({f} factors)"
                for f in (16, 32)
            ),
            word(by_layer[f, 3, False] <= by_layer[f, 3, True] - 0.05 for f in (16, 32)),
        ),
        (
            "Three to six films not seen for each one seen is best, one is too few",
            "hits: " + ", ".join(f"{h:.3f} ({n})" for n, h in many_unseen.items()),
            word([3 <= favorite <= 6, many_unseen[favorite] >= many_unseen[1] + 0.005]),
        ),
        ("All this holds for Pinterest too", "left out, for its time", "not tested"),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
