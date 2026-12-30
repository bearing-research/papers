# @name The main claims, tested
NOTHING = ("", "not tested")
own = claims["verdict"]
new_kinds = mean_recall.loc[["electronics", "kitchen"]]
trusting = f1_of["LIME"] - f1_of["trust everything"]
counted = at_ten["LIME"].sub(
    right_pick.xs("importances", level="explanations").droplevel([1, 2]), 0
)

MAIN = [
    (
        "Its explanations are faithful to the model",
        "section 5.2; its figures 6 and 7",
        (
            f"words found: {span(lines_only['LIME'])}% of a regression's, "
            f"{span(trees_only['LIME'])}% of a tree's",
            word(over_90(own_cases)),
        ),
        (
            f"electronics and kitchen: {span(new_kinds['LIME'])}%; taking one word out at a time "
            f"finds {span(mean_recall['one word out'])}%",
            word(
                [(new_kinds.loc[name, "LIME"] > 90).all() for name in ("electronics", "kitchen")]
                + list(mean_recall["LIME"] >= mean_recall["one word out"])
            ),
        ),
    ),
    (
        "They help decide whether to trust a prediction",
        "section 5.3; its table 1",
        (claims["here"][2], own[2]),
        (
            f"against trusting everything: {span(trusting)} points of F1",
            word(trusting >= 1),
        ),
    ),
    (
        "They help choose the better of two models",
        "section 5.4; its figure 8",
        (claims["here"][3], own[3]),
        (
            f"against a model's own importances: {counted.min(axis=None):+.0f} to "
            f"{counted.max(axis=None):+.0f} points",
            word(counted.min(axis=1) >= 0),
        ),
    ),
    (
        "With LIME, the submodular pick beats a random pick",
        "section 5.4; its figure 8",
        (claims["here"][4], own[4]),
        NOTHING,
    ),
    (
        "It is fairly robust to its own sampling",
        "section 3.3",
        (claims["here"][5] + ", with 15,000 samples", own[5]),
        (
            f"with 5,000 samples {span(shared['as in the paper', 5000])}",
            word(shared["as in the paper", 5000] >= 9),
        ),
    ),
    (
        "Accuracy on held-out data can mislead",
        "sections 3.5, 6.1 and 6.2",
        (claims["here"][6], own[6]),
        (
            f"without headers and quotes: {as_written['later posts']:.1f}% and "
            f"{as_written['web pages']:.1f}%",
            word(
                [
                    as_written["later posts"] < as_they_are["later posts"],
                    as_written["web pages"] > as_they_are["web pages"],
                ]
            ),
        ),
    ),
    ("People choose and improve models with it", "section 6", NOTHING, NOTHING),
    ("It explains images too", "section 3.6; its figure 4", NOTHING, NOTHING),
]
main_claims = pd.DataFrame(
    [(claim, where, *here, *beyond) for claim, where, here, beyond in MAIN],
    columns=["main claim", "where", "on its own setup", "there", "beyond it", "beyond"],
)
main_claims
