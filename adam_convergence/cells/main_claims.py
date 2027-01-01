# @name The main claims, tested
NOTHING = ("", "not tested")
usual = remembered[remembered["beta 2"] == 0.999].set_index("one large slope in")
everyday = usual["with Adam's correction"]
MAIN = [
    (
        0,
        "abstract; section 5; figure 1",
        (
            "everyday Adam, which remembers ten times as long and corrects its start: ends at "
            + ", ".join(f"{end:.2f} (one in {apart:,})" for apart, end in everyday.items()),
            word(everyday > 0.9),
        ),
    ),
    (1, "section 5; figure 1", NOTHING),
    (2, "abstract; section 5; figure 1", NOTHING),
    (3, "section 5.1; appendix", NOTHING),
    (4, "section 5; figure 2", NOTHING),
    (5, "section 5", NOTHING),
    (6, "section 5; figure 2", NOTHING),
]
main_claims = pd.DataFrame(
    [
        (claims["the paper says"][n], where, claims["here"][n], claims["verdict"][n], *beyond)
        for n, where, beyond in MAIN
    ]
    + [
        (
            "On small photos it does considerably better",
            "section 5; figure 2",
            *NOTHING,
            "a smaller network, 6,000 steps: " + told(photo_curves, photo_best, "photos"),
            word(clearly(ahead(photo_curves, "photos", which)) for which in (0, 1)),
        )
    ],
    columns=["main claim", "where", "on its own setup", "there", "beyond it", "beyond"],
)
main_claims
