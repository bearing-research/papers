# @name What the paper says, checked
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    if not marks:
        raise ValueError("nothing was checked")
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


def over_90(table):
    """One mark a row: is LIME above 90, and the best of the paper's four ways?"""
    if table[["LIME", *THEIRS]].isna().any(axis=None):
        raise ValueError("a result is missing")
    return list((table["LIME"] > 90) & (table["LIME"] > table[THEIRS].max(axis=1)))


def span(scores):
    return f"{scores.min():.1f} to {scores.max():.1f}"


THEIRS = ["random", "parzen", "greedy"]
own_cases = mean_recall.loc[list(PAPER_RECALL)]
AS_CODED = "LIME, or all words if it has none"
lines_only = own_cases.xs("sparse regression", level="model")
trees_only = own_cases.xs("decision tree", level="model")

f1_of = trust.pivot_table(index=["reviews of", "model"], columns="user", values="F1", sort=False)

at_ten = right_pick.xs(10, level="seen").unstack(["explanations", "picked"])
lead_on_greedy = pd.concat(
    [at_ten["LIME", way] - at_ten["greedy", way] for way in ("submodular", "random")]
)

# The same pair of models with either way to pick reviews, so the two are compared pair by pair.
by_pair = choices[choices["explanations"] == "LIME"].pivot_table(
    index=["reviews of", "pair", "picked"], columns="seen", values="right, %"
)
gain = by_pair.xs("submodular", level="picked") - by_pair.xs("random", level="picked")
gain_error = gain.std() / len(gain) ** 0.5

shared = steady.groupby(["reviews of", "model", "samples"])[["as in the paper", "constant fitted"]]
shared = shared.mean().unstack("samples")
as_they_are, as_written = (row for _, row in posts_table.set_index("posts").iterrows())

claims = pd.DataFrame(
    [
        (
            "LIME finds over 90% of the words a sparse regression uses, the most of four ways",
            f"{span(lines_only['LIME'])}%; next best {lines_only[THEIRS].max(axis=1).max():.1f}%",
            word(over_90(lines_only)),
        ),
        (
            "The same for a decision tree",
            f"{span(trees_only['LIME'])}%; counted as the authors' code does, "
            f"{span(trees_only[AS_CODED])}%",
            word(over_90(trees_only)),
        ),
        (
            "It tells which predictions to trust: F1 above 90, the best of four ways",
            f"F1 {span(f1_of['LIME'])}; parzen {span(f1_of['parzen'])}, "
            f"greedy {span(f1_of['greedy'])}, random {span(f1_of['random'])}",
            word(over_90(f1_of)),
        ),
        (
            "Its users choose the better of two models more often than users of greedy",
            f"{lead_on_greedy.min():+.0f} to {lead_on_greedy.max():+.0f} points, 10 seen",
            word(lead_on_greedy >= 5),
        ),
        (
            "With LIME, the submodular pick beats a random pick, most of all when few are seen",
            f"{gain[5].mean():+.1f} points at 5 seen (standard error {gain_error[5]:.1f}), "
            f"{gain[10].mean():+.1f} at 10",
            word([gain[5].mean() > 2 * gain_error[5] and gain[5].mean() > gain[10].mean() > 0]),
        ),
        (
            "It is fairly robust to its own sampling",
            f"two runs share {span(shared['as in the paper', 15_000])} of 10 words",
            word(shared["as in the paper", 15_000] >= 9),
        ),
        (
            "A model right on 94% of posts is right on 57% of web pages on the same subjects",
            f"{as_they_are['later posts']:.1f}% and {as_they_are['web pages']:.1f}%",
            word([as_they_are["later posts"] >= 90 and as_they_are["web pages"] <= 65]),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
