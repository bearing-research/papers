# @name The main claims, tested
NOTHING = ("", "not tested")
own = [*zip(claims["here"], claims["verdict"], strict=True)]
clothes_gain, clothes_error = lower_by(clothes_runs, "trained on attacks", "dropout alone")
ratio = line["rise, share of the foretold"]
eps_by_side = by_pixels.loc["softmax", "middle smallest eps"]
steps_down = [eps_by_side[49] / eps_by_side[196], eps_by_side[196] / eps_by_side[784]]
halves = transfer.loc["softmax, other half of the data"]

MAIN = [
    (
        "One cheap step makes many models give wrong answers, and sure ones",
        "section 4",
        own[0],
        (
            f"clothes, 0.1 a pixel: softmax {clothes.loc['softmax', 'attacked, %']:.1f}%, maxout "
            f"{clothes.loc['dropout alone', 'attacked, %']:.1f}%",
            word(clothes.loc[["softmax", "dropout alone"], "attacked, %"] >= 80),
        ),
    ),
    (
        "The cause is that networks are too linear, in many dimensions, not too nonlinear",
        "sections 3, 4 and 8; its figures 2 and 4",
        own[1],
        (
            f"scores rise by {ratio:.2f} of what a straight line foretells; with a quarter of the "
            f"pixels the smallest attack that works is {steps_down[1]:.2f} times as large, with a "
            f"quarter of those {steps_down[0]:.2f} times",
            word([0.75 <= ratio <= 1.33, *(step >= 1.5 for step in steps_down)]),
        ),
    ),
    (
        "The same examples fool other models, which agree on the wrong answer",
        "section 8",
        own[2],
        (
            f"learned from separate halves of the digits: softmax fooled on "
            f"{halves['wrong, %']:.1f}%; the same answer "
            f"{halves['the same wrong answer, %']:.1f}%, "
            f"if shuffled {halves['if shuffled, %']:.1f}%",
            word(
                [
                    halves["wrong, %"] >= 50,
                    halves["the same wrong answer, %"] >= 70,
                    halves["the same wrong answer, %"] - halves["if shuffled, %"] >= 10,
                ]
            ),
        ),
    ),
    (
        "Training on such examples regularizes, beyond dropout",
        "section 6",
        own[3],
        (
            f"clothes: {clothes.loc['dropout alone', 'wrong, %']:.2f} to "
            f"{clothes.loc['trained on attacks', 'wrong, %']:.2f}% wrong, {-clothes_gain:+.2f} "
            f"points (standard error {clothes_error:.2f})",
            word([clothes_gain > 2 * clothes_error]),
        ),
    ),
    (
        "It makes a network somewhat resistant",
        "section 6",
        own[4],
        (
            f"attacked in 40 small steps: fooled on {taught['attacked in 40 steps, %']:.1f}%",
            word([taught["attacked in 40 steps, %"] <= 35]),
        ),
    ),
    ("Noise and L1 decay do not do the same", "sections 5 and 6", own[5], NOTHING),
    ("Linear models cannot learn to resist", "sections 6 and 10", own[6], NOTHING),
    (
        "RBF networks resist: they are unsure when they are fooled",
        "section 7",
        own[7],
        (
            f"the surest wrong answer within reach: {rbf_table['sure there, %']:.1f}% sure",
            word([rbf_table["sure there, %"] <= 10]),
        ),
    ),
    ("Averaging many networks does not help", "section 9", own[8], NOTHING),
    ("Pure noise is taken for a digit", "appendix", own[9], NOTHING),
    ("Learning to model the pictures themselves does not help", "section 9", NOTHING, NOTHING),
    (
        "The attack works on photos, against convolutional networks",
        "section 4; its figure 1",
        NOTHING,
        NOTHING,
    ),
]
main_claims = pd.DataFrame(
    [(claim, where, *here, *beyond) for claim, where, here, beyond in MAIN],
    columns=["main claim", "where", "on its own setup", "there", "beyond it", "beyond"],
)
main_claims
