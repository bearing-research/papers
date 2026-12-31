# @name The main claims, tested
NOTHING = ("", "not tested")
own, here = claims["verdict"], claims["here"]
worn_lead = leads(clothes, after=1)
few_end = few[few["millions"] == few["millions"].max()].set_index("latent")
few_gap = few_end["learned from"] - few_end["new"]
calmer = noise["the usual way, compared"] / noise["KL by hand"]

MAIN = [
    (
        "It learns faster and ends better than wake and sleep, for any number of latent variables",
        "section 5; its figure 2",
        (f"{here[0]}; {here[1]}", word(own[[0, 1]] == "holds")),
        (
            f"clothes: ahead by {listed(worn_lead['last'])} with 3, 20 and 200",
            word(worn_lead["last"] >= 1),
        ),
    ),
    (
        "More latent variables than needed do not overfit",
        "section 5; its figure 2",
        (here[2], own[2]),
        (
            f"with 1,000 digits, new ones: {few_end['new'][20]:.1f} with 20, "
            f"{few_end['new'][200]:.1f} with 200; ahead on the ones learned from by "
            f"{few_gap[20]:.1f} and {few_gap[200]:.1f}",
            word(
                [
                    few_end["new"][200] >= few_end["new"][20] - 1,
                    few_gap[200] <= few_gap[20] + 1,
                ]
            ),
        ),
    ),
    (
        "One random draw for each digit is enough in batches of 100",
        "section 2.3",
        (here[3], own[3]),
        NOTHING,
    ),
    (
        "Its slope is far less noisy than the usual one",
        "sections 2.2 and 2.4",
        (here[4], own[4]),
        (
            "the usual one with the others' average taken off: "
            f"{calmer.min():,.0f} to {calmer.max():,.0f} times the variance",
            word(calmer >= 10),
        ),
    ),
    (
        "Working out the KL part by hand makes it less noisy still",
        "section 2.3",
        (here[5], own[5]),
        NOTHING,
    ),
    (
        "New digits are more likely than after wake and sleep, and than after Monte Carlo EM when "
        "there is a lot to learn from",
        "section 5; its figure 3",
        (f"wake and sleep: {here[6]}; Monte Carlo EM: {here[7]}", word(own[[6, 7]] == "holds")),
        NOTHING,
    ),
    ("It works on pictures of a face, in greys", "section 5; its figure 2", NOTHING, NOTHING),
]
main_claims = pd.DataFrame(
    [(claim, where, *on, *beyond) for claim, where, on, beyond in MAIN],
    columns=["main claim", "where", "on its own setup", "there", "beyond it", "beyond"],
)
main_claims
