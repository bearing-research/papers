# @name The main claims, tested
WHERE = (
    "abstract; section 4.2; figure 4; table 2",
    "section 4.2; figure 4",
    "section 4.2; table 2",
    "abstract; section 4.4; table 3",
    "section 4.4; table 3",
    "section 4.4",
    "section 4.3; figure 7",
    "section 4; figure 4",
)
full = among_table.pivot_table(index="way", columns="factors", values="hits")


def among_each(way):
    return ", ".join(f"{full.loc[way, f]:.3f}" for f in FACTORS)


rivals = {f: hits.loc["plain product", 3 * f] for f in FACTORS}
MORE = [
    (
        "next to a plain product with as many numbers a person, so three times the factors, its "
        f"settings chosen on the films held back: NeuMF {at_each('NeuMF')}, product "
        + ", ".join(f"{rivals[f]:.3f}" for f in FACTORS),
        word(hits.loc["NeuMF", f] >= rivals[f] + 0.005 for f in FACTORS),
    ),
    (
        "and when the film is ranked among all films, not 100? "
        + "; ".join(f"{way} {among_each(way)}" for way in ("GMF", "BPR")),
        word(full.loc["GMF", f] > full.loc["BPR", f] for f in FACTORS),
    ),
    (
        "and when the film is ranked among all films, not 100? from the halves "
        f"{among_each('NeuMF')}; from scratch {among_each('NeuMF from scratch')}",
        word([sum(full.loc["NeuMF"] > full.loc["NeuMF from scratch"]) >= 3]),
    ),
]
BEYOND = dict(enumerate(MORE))
NOTHING = ("", "not tested")
main_claims = pd.DataFrame(
    [
        (says, where, here, there, *BEYOND.get(n, NOTHING))
        for n, ((says, here, there), where) in enumerate(
            zip(claims.itertuples(index=False), WHERE, strict=True)
        )
    ],
    columns=["main claim", "where", "on its own setup", "there", "beyond it", "beyond"],
)
main_claims
