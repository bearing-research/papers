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
# What the words add to the links, by split, beside what the links add to the words.
words_add = words_help.set_index(["split", "dataset"])["words_add"]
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
        (
            f"the links add {each(links_help)} points; the words {each(words_add["the paper's"])}",
            word([*(links_help > 5), *(words_add["the paper's"] > 5)]),
        ),
        (
            f"on random splits, the links add {each(mlp)}; the words {each(words_add['random'])}",
            word([*(mlp > 5), *(words_add["random"] > 5)]),
        ),
    ),
    (
        "Its rule for passing words along links does best of the seven",
        "section 1; table 3",
        (each(lead) + " points ahead of the next", word(lead > 0.5)),
        (f"on random splits, clearly best on {clear.sum()} of {len(clear)} networks", word(clear)),
    ),
    (
        "Its training time grows in line with the links",
        "abstract; figure 2",
        (claims["here"].iloc[-1], claims["verdict"].iloc[-1]),
        UNTESTED,
    ),
]
main_claims = pd.DataFrame(
    [(claim, where, *own, *beyond) for claim, where, own, beyond in MAIN],
    columns=["main claim", "where", "on its own setup", "there", "beyond it", "beyond"],
)
main_claims
