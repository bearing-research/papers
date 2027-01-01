# @name What the paper says, checked
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    if not marks:
        raise ValueError("nothing was checked")
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


def ahead(better, worse):
    """How much more one way of masking moves the log-odds than another on the same pictures, and
    the standard error of that. The three networks see the same eights, so they are averaged."""
    gap = (moved[better] - moved[worse]).groupby(np.arange(len(moved)) % len(eights)).mean()
    return gap.mean(), gap.std() / len(gap) ** 0.5


PAIRS = (
    ("Kernel SHAP", "first DeepLIFT"),
    ("Kernel SHAP", "LIME"),
    ("new DeepLIFT", "first DeepLIFT"),
)
gaps = {pair: ahead(*pair) for pair in PAIRS}
told = stories.set_index(["story", "who says"])[["1", "2", "3"]].astype(float)
people = told.xs("people, most often (the paper's figure 4)", level="who says")
off = {
    who: (told.xs(who, level="who says") - people).abs().max(axis=1).dropna()
    for who in ("Kernel SHAP", "LIME", "first DeepLIFT")
}
faster = seconds["Kernel SHAP"] / seconds["new DeepLIFT"]


def at(method, runs=1000):
    return " and ".join(f"{near[name, method, runs]:.0f}%" for name in TREES)


claims = pd.DataFrame(
    [
        (
            "Kernel SHAP comes near the true values with fewer runs of the model than Shapley "
            "sampling",
            f"off after 200 runs by {at('Kernel SHAP', 200)} of all credit, sampling by "
            f"{at('Shapley sampling', 200)}; after 1,000 by {at('Kernel SHAP')} and "
            f"{at('Shapley sampling')}",
            word(
                near[name, "Kernel SHAP", runs] < near[name, "Shapley sampling", runs]
                for name in TREES
                for runs in RUNS
            ),
        ),
        (
            "LIME's values differ from Shapley's, and more runs do not mend that",
            f"off after 200 runs by {at('LIME', 200)}, after 1,000 by {at('LIME')}",
            word(
                [near[name, "LIME", 1000] >= 2 * near[name, "Kernel SHAP", 1000] for name in TREES]
                + [near[name, "LIME", 1000] >= 0.8 * near[name, "LIME", 200] for name in TREES]
            ),
        ),
        (
            "SHAP gives the credit that people give, and LIME and DeepLIFT do not",
            "farthest from the people's most common answer: "
            + ", ".join(f"{who} {away.max():.2f}" for who, away in off.items()),
            word(
                [off["Kernel SHAP"].max() <= 0.05]
                + [away.min() > 0.5 for who, away in off.items() if who != "Kernel SHAP"]
            ),
        ),
        (
            "SHAP finds the pixels that turn an 8 into a 3 best, and DeepLIFT does better when it "
            "is brought nearer to SHAP",
            "the log-odds move by "
            + ", ".join(
                f"{moved[name].mean():.1f} ({name})"
                for name in ("Kernel SHAP", "new DeepLIFT", "LIME", "first DeepLIFT")
            )
            + "; ahead by "
            + ", ".join(
                f"{mean:.2f} ({a} over {b}, standard error {error:.2f})"
                for (a, b), (mean, error) in gaps.items()
            ),
            word(mean > 2 * error for mean, error in gaps.values()),
        ),
        (
            "Going back through a network once is a fast stand-in for its SHAP values",
            f"correlation with Kernel SHAP {alike['new DeepLIFT']:.2f}, and {faster:,.0f} times as "
            "fast",
            word([alike["new DeepLIFT"] > 0.8, faster >= 100]),
        ),
        (
            "Max SHAP is exact for a maximum, and fast",
            f"off by {largest['largest difference'].max():.0e} at most; with 15 inputs "
            f"{largest['Max SHAP, ms'].iloc[-1]:.2f} ms, where trying every set takes "
            f"{largest['every set, ms'].iloc[-1]:.0f}",
            word(
                [
                    largest["largest difference"].max() < 1e-9,
                    (largest["Max SHAP, ms"] < largest["every set, ms"])[
                        largest["inputs"] >= 10
                    ].all(),
                ]
            ),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
