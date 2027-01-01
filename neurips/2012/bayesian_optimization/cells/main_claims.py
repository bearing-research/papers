# @name The main claims, tested
NOTHING = ("", "not tested")
kernel_lead = lead(digit_bests, "GP, averaged", "GP, squared exponential")
chance_ends = {
    "Branin-Hoo": (
        hill_bests["GP, averaged"][:, -1],
        [best[-1] for best, _ in twice["Branin-Hoo"]],
    ),
    "digits": (digit_bests["GP, averaged"][:, -1], [best[-1] for best, _ in twice["digits"]]),
}
MAIN = [
    (0, "abstract; sections 3.2 and 4.1; figure 3", NOTHING),
    (
        1,
        "section 4.1; figure 3a",
        (
            "against twice as many tries by chance: "
            f"{chance_ends['Branin-Hoo'][0].mean():.2f} against "
            f"{np.mean(chance_ends['Branin-Hoo'][1]):.2f}",
            word([chance_ends["Branin-Hoo"][0].mean() < np.mean(chance_ends["Branin-Hoo"][1])]),
        ),
    ),
    (
        2,
        "section 4.1; figure 3b",
        (
            "against twice as many tries by chance: "
            f"{100 * chance_ends['digits'][0].mean():.2f} against "
            f"{100 * np.mean(chance_ends['digits'][1]):.2f}% wrong",
            word([chance_ends["digits"][0].mean() < np.mean(chance_ends["digits"][1])]),
        ),
    ),
    (3, "abstract; sections 3.2, 4.2 and 4.3", NOTHING),
    (4, "abstract; section 3.3; figures 4 and 5", NOTHING),
]
OTHERS = [
    (
        "A Matern 5/2 kernel beats the usual squared exponential",
        "sections 3.1 and 4.3; figure 5c",
        NOTHING,
        (
            f"digits: the best error so far is lower by {100 * kernel_lead[0]:.2f} points (standard "
            f"error {100 * kernel_lead[1]:.2f})",
            word([kernel_lead[0] > 2 * kernel_lead[1]]),
        ),
    ),
    (
        "On a model of Wikipedia's topics it beats a grid with far fewer tries",
        "section 4.2; figure 4",
        NOTHING,
        NOTHING,
    ),
    (
        "On a network for small photos it beats an expert by 3 points",
        "abstract; section 4.4; figure 6",
        NOTHING,
        NOTHING,
    ),
]
main_claims = pd.DataFrame(
    [
        (claims["the paper says"][n], where, claims["here"][n], claims["verdict"][n], *beyond)
        for n, where, beyond in MAIN
    ]
    + [(claim, where, *here, *beyond) for claim, where, here, beyond in OTHERS],
    columns=["main claim", "where", "on its own setup", "there", "beyond it", "beyond"],
)
main_claims
