# @name What the paper has
# Its tables 1 and 4: % right in training and on new photos, for its two plain networks.
PAPER_TABLE = pd.DataFrame(
    [
        ("MLP 1x512", 0, "no", 100.0, 50.51),
        ("MLP 1x512", 0, "yes", 99.80, 50.39),
        ("MLP 1x512", 1, "no", 99.34, 10.61),
        ("MLP 1x512", 1, "yes", 99.21, None),
        ("MLP 3x512", 0, "no", 100.0, 52.39),
        ("MLP 3x512", 0, "yes", 100.0, 53.35),
        ("MLP 3x512", 1, "no", 100.0, 10.48),
        ("MLP 3x512", 1, "yes", 100.0, None),
    ],
    columns=["network", "wrong", "weight decay", "train", "test"],
).set_index(["network", "wrong", "weight decay"])
# Its figure 1, for MLP 1x512, read from the drawing, which keeps every point as a number.
PAPER_FIGURE = pd.DataFrame(
    {
        "times longer": [1, 1.29, 1.43, 1.57, 1.68, 1.78, 1.93, 1.93, 1.97, 2.00, 1.97],
        "test error": [49.5, 58.5, 65.7, 71.9, 75.8, 79.6, 86.6, 86.6, 88.4, 89.5, 89.9],
    },
    index=pd.Index([n / 10 for n in range(11)], name="wrong"),
)
PAPER_KERNEL = {"digits": 1.2, "photos": 46}  # table 3: % wrong on new pictures
PAPER_FIGURE.reset_index()
