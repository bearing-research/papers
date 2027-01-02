# @name The main claims, tested
NOTHING = ("", "not tested")
WHERE = (
    "abstract; section 5.1; figure 3",
    "section 5.1; figure 3",
    "section 5.2; figure 4",
    "section 5.3; figure 5",
    "section 4.2",
    "section 4.2",
)
exact_library = library.set_index("tree")
BEYOND = {
    0: (
        "the authors' newer way for trees gives our exact values to "
        f"{exact_library['largest difference from ours'].max():.0e}, in "
        f"{1000 * exact_library['library, exact, ms a row'].max():.0f} millionths of a second",
        word([exact_library["largest difference from ours"].max() < 1e-6]),
    ),
    2: (
        "real data with columns that go together: the definition and what SHAP does in practice put "
        f"the same column first in {100 * same_first:.0f}% of rows; {100 * apart:.0f}% of the "
        "credit is on other columns",
        word([same_first >= 0.9]),
    ),
}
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
