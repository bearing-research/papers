# @name The main claims, tested
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


UNTESTED = ("", "not tested")
mlp = leads[leads["model"] == "Multi-layer perceptron"].set_index("dataset")["ahead_by"]
rivals = leads[leads["model"] != "Multi-layer perceptron"]
# Clear when the lead is larger than its own give or take, over every other model.
clear = (rivals["ahead_by"] > rivals["give_or_take"]).groupby(rivals["dataset"]).all()
MAIN = [
    (
        "It beats related methods by a significant margin on citation networks",
        "abstract; table 2",
        (
            each(scores["here"] - scores["best_before"]) + " points ahead",
            word(scores["here"] - scores["best_before"] > 1),
        ),
        UNTESTED,
    ),
    ("It does so on a knowledge graph too", "abstract; table 2", UNTESTED, UNTESTED),
    (
        "It learns from the links and the words together",
        "abstract; table 3",
        (each(links_help) + " points better than without links", word(links_help > 5)),
        ("on random splits, " + each(mlp) + " points", word(mlp > 5)),
    ),
    (
        "Its rule for passing words along links does best of the seven",
        "section 1; table 3",
        (each(lead) + " points ahead of the next", word(lead > 0.5)),
        (f"on random splits, clearly best on {clear.sum()} of {len(clear)} networks", word(clear)),
    ),
    (
        "Its time grows in line with the links, and it trains fast",
        "abstract; figure 2",
        UNTESTED,
        UNTESTED,
    ),
]
main_claims = pd.DataFrame(
    [(claim, where, *own, *beyond) for claim, where, own, beyond in MAIN],
    columns=["main claim", "where", "on its own setup", "there", "beyond it", "beyond"],
)
main_claims
