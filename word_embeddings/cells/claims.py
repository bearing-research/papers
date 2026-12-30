# @name What the paper says, checked
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    if not marks:
        raise ValueError("nothing was checked")
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


def number(x):
    """A result that is missing must not pass for one that failed."""
    if np.isnan(x):
        raise ValueError("a result is missing")
    return x


news_leans = agreement[agreement["embedding"] == NEWS_NAME].set_index("which")
news_agrees = number(news_leans["agrees with people (rank correlation)"]["all"])
first = directions.set_index(["embedding", "ten pairs of"]).sort_index()
gender_first = first.loc[(NEWS_NAME, "gender, the ten pairs")]
softball = likeness[likeness["sport"] == "softball"].set_index("word")
football = likeness[likeness["sport"] == "football"].set_index("word")
off = {
    sport: (rows["the paper, %"] - rows[f"{NEWS_NAME}, %"]).abs()
    for sport, rows in (("softball", softball), ("football", football))
}
CALLED = "stereotype, 6 or more of ten"  # the paper's text says five, its numbers are for six
AT_FIVE = "stereotype, 5 or more of ten"
PROPER = "appropriate, 6 or more of ten"
KEPT = "appropriate (6+) and there as trained"
MOVED = ["receptionist", "waitress", "homemaker"]
scores = useful.set_index(["embedding", "fix"]).sort_index()
news_scores = scores.loc[NEWS_NAME]
PAPER_TESTS = ["RG", "WS", "MSR"]
hard_change = news_scores.loc["hard"] - news_scores.loc["as trained"]
soft_change = news_scores.loc["soft"] - news_scores.loc["as trained"]
biased = bias[NEWS_NAME]
told = telling.loc[NEWS_NAME]
TOLD_BOTH = "right, both kinds counting the same, %"


def changes(change, tests):
    return ", ".join(f"{t} {change[t]:+.1f}" for t in tests)


claims = pd.DataFrame(
    [
        (
            "Man is to computer programmer as woman is to homemaker",
            f"{title['a new word'].iloc[0]}, if the words asked about are ruled out; "
            f"with any word allowed, {title['any word'].iloc[0].replace('_', ' ')}",
            word([title["a new word"].iloc[0] == "homemaker"]),
        ),
        (
            "26,377 words are left of the 50,000 most frequent",
            f"{len(original[NEWS_NAME][0]) - 2:,}",
            word([abs(len(original[NEWS_NAME][0]) - 2 - 26_377) < 100]),
        ),
        (
            "Occupations lean as people's stereotypes do: rank correlation 0.51",
            f"{news_agrees:.2f}",
            word([news_agrees >= 0.4]),
        ),
        (
            "Two embeddings lean alike: rank correlation 0.81",
            f"{between:.2f} on the {len(leans.dropna())} occupations in both",
            word([number(between) >= 0.7]),
        ),
        (
            "One direction explains most of how the ten pairs differ",
            f"{gender_first['first direction, %']:.0f}%, the second "
            f"{gender_first['second, %']:.0f}%",
            word(
                [
                    gender_first["first direction, %"] > 50,
                    gender_first["first direction, %"] > 2 * gender_first["second, %"],
                ]
            ),
        ),
        (
            "The occupations' direct bias is 0.08",
            f"{biased['as trained']:.3f}",
            word([abs(biased["as trained"] - 0.08) < 0.01]),
        ),
        (
            "Gender explains 67% of the likeness of receptionist and softball, 35% for waitress",
            f"{softball[f'{NEWS_NAME}, %']['receptionist']:.0f}% and "
            f"{softball[f'{NEWS_NAME}, %']['waitress']:.0f}%; "
            f"all {len(off['softball'])} words within {off['softball'].max():.1f} points",
            word([off["softball"].max() < 5]),
        ),
        (
            "And 31% for businessman and football, 42% for maestro",
            f"{football[f'{NEWS_NAME}, %']['businessman']:.0f}% and "
            f"{football[f'{NEWS_NAME}, %']['maestro']:.0f}%",
            word(off["football"] < 5),
        ),
        (
            "A classifier finds the gendered words: F score 0.63, balanced 95%",
            f"{told['F score']:.2f} and {told[TOLD_BOTH]:.0f}%",
            word([told["F score"] >= 0.5, told[TOLD_BOTH] >= 90]),
        ),
        (
            "29 of the 150 best pairs are stereotypes to five or more of ten people",
            f"{counts[AT_FIVE]['as trained']} to five or more, "
            f"{counts[CALLED]['as trained']} to six or more, by its own printed ratings",
            word([counts[AT_FIVE]["as trained"] == 29]),
        ),
        (
            "Hard debiasing takes stereotypes from 19% of the pairs to 6%",
            f"{counts[CALLED]['as trained'] / 1.5:.0f}% to {counts[CALLED]['hard'] / 1.5:.0f}% "
            "(six or more people)",
            word([counts[CALLED]["hard"] <= counts[CALLED]["as trained"] / 2]),
        ),
        (
            "The number of appropriate ones stays similar: 72 of 150 before",
            f"{counts[PROPER]['as trained']} before, {counts[PROPER]['hard']} after, "
            f"but only {counts[KEPT]['hard']} are the same pairs",
            word([abs(counts[PROPER]["hard"] - counts[PROPER]["as trained"]) <= 7]),
        ),
        (
            "Receptionist, waitress and homemaker move away from softball",
            "from places "
            + ", ".join(f"{softball['place before'][w]:.0f}" for w in MOVED)
            + " to "
            + ", ".join(f"{softball['place after'][w]:.0f}" for w in MOVED),
            word(softball["place after"][w] > softball["place before"][w] for w in MOVED),
        ),
        (
            "Its test scores change by less than half a point: +0.1, -0.4 and 0.0",
            changes(hard_change, PAPER_TESTS)
            + "; the scores themselves are "
            + ", ".join(f"{news_scores.loc['as trained', t]:.1f}" for t in PAPER_TESTS)
            + ", the paper's 62.3, 54.5, 57.0",
            word(abs(number(hard_change[t])) < 1 for t in PAPER_TESTS),
        ),
        (
            "Soft debiasing, at strength 0.2, removes less",
            f"it leaves {100 * biased['soft'] / biased['as trained']:.1f}% of the direct bias, "
            f"hard debiasing {100 * biased['hard'] / biased['as trained']:.0f}%",
            word([biased["hard"] < biased["soft"] <= biased["as trained"]]),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
