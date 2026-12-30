# @name The main claims, tested
NOTHING = ("", "not tested")
own = claims["verdict"]
NOT_BY_DEFINITION = "not gendered by definition"
ASKED_PEOPLE = "agrees with people (rank correlation)"
elsewhere = agreement[
    (agreement["embedding"] == WEB_NAME) | (agreement["which"] == NOT_BY_DEFINITION)
][ASKED_PEOPLE]
web_first = first.loc[(WEB_NAME, "gender, the ten pairs")]
web_softball = softball[f"{WEB_NAME}, %"].dropna()
web_told = telling.loc[WEB_NAME]
gender_left = leftover[leftover["taken out"] == "gender"]
left_scores = gender_left[TESTS].to_numpy().ravel()
all_changes = pd.concat(
    {name: scores.loc[(name, "hard")] - scores.loc[(name, "as trained")] for name in original}
)
new_changes = all_changes.drop([(NEWS_NAME, t) for t in PAPER_TESTS])
family = all_changes.xs("Google, family", level=1)
MAIN = [
    (
        "The embedding carries the stereotypes people report",
        "abstract; section 4",
        (claims["here"][2] + ", the paper 0.51", own[2]),
        (
            f"{elsewhere.min():.2f} to {elsewhere.max():.2f} on the web embedding, and on "
            "occupations not gendered by definition",
            word(number(x) >= 0.4 for x in elsewhere),
        ),
    ),
    (
        "Another embedding, from other text, leans the same way",
        "section 4; its figure 4",
        (claims["here"][3] + ", the paper 0.81", own[3]),
        NOTHING,
    ),
    (
        "One direction captures most of gender",
        "abstract; section 5.1",
        (claims["here"][4], own[4]),
        (
            f"{web_first['first direction, %']:.0f}% and {web_first['second, %']:.0f}% on the "
            "web embedding",
            word(
                [
                    web_first["first direction, %"] > 50,
                    web_first["first direction, %"] > 2 * web_first["second, %"],
                ]
            ),
        ),
    ),
    (
        "Gender is a large part of why some neutral words are alike",
        "section 5.3; its figure 3",
        (claims["here"][6], own[6]),
        (
            "on the web embedding, "
            + ", ".join(f"{x:.0f}% for {w}" for w, x in web_softball.items() if w in MOVED),
            word((web_softball - softball["the paper, %"]).dropna()[MOVED].abs() < 5),
        ),
    ),
    (
        "The vectors tell words gendered by definition from the rest",
        "abstract; section 7",
        (claims["here"][8], own[8]),
        (
            f"{web_told['F score']:.2f} and {web_told[TOLD_BOTH]:.0f}% on the web embedding",
            word([web_told["F score"] >= 0.5, web_told[TOLD_BOTH] >= 90]),
        ),
    ),
    (
        "Hard debiasing removes most stereotyped pairs and leaves as many proper ones",
        "abstract; section 8",
        (
            f"stereotypes {counts[CALLED]['as trained']} to {counts[CALLED]['hard']}, proper "
            f"{counts[PROPER]['as trained']} to {counts[PROPER]['hard']}, "
            f"{counts[KEPT]['hard']} of them the same pairs",
            word([own[10] == "holds", own[11] == "holds"]),
        ),
        NOTHING,
    ),
    (
        "It reduces bias among neutral words too",
        "abstract; section 8",
        (claims["here"][12], own[12]),
        (
            f"which way words leaned can still be told, {left_scores.min():.0f} to "
            f"{left_scores.max():.0f}% right; so it can for random directions",
            word(s < 60 for s in left_scores),
        ),
    ),
    (
        "The embedding stays as useful",
        "abstract; section 8, table 1",
        (changes(hard_change, PAPER_TESTS), own[13]),
        (
            f"Google's family analogies {family.min():+.1f} and {family.max():+.1f}, every "
            f"other score within {new_changes.drop('Google, family', level=1).abs().max():.1f}",
            word(abs(number(c)) < 1 for c in new_changes),
        ),
    ),
    (
        "Soft debiasing removes less than hard debiasing",
        "section 8",
        (claims["here"][14], own[14]),
        NOTHING,
    ),
]
main_claims = pd.DataFrame(
    [(claim, where, *here, *beyond) for claim, where, here, beyond in MAIN],
    columns=["main claim", "where", "on its own setup", "there", "beyond it", "beyond"],
)
main_claims
