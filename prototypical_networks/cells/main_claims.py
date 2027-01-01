# @name The main claims, tested
NOTHING = ("", "not tested")
over_cosine = [
    ahead("prototypes, 1 shown", "matching, 1 shown", 20, 1),
    ahead("prototypes, 5 shown", "prototypes by cosine, 5 shown", 20, 5),
]
over_scaled = [
    ahead(f"prototypes, {shown} shown", f"matching, cosine times 10, {shown} shown", 20, shown)
    for shown in (1, 5)
]
strangers = ahead("other characters of theirs too", "no strange alphabet", 20, 1)


def own(number):
    return claims["the paper says"][number], claims["here"][number], claims["verdict"][number]


MAIN = [
    (
        own(0),
        "abstract; section 3.1; table 1",
        (
            "new alphabets, not only new characters: "
            f"{percent('no strange alphabet', 20, 1):.1f}% among twenty from one, and "
            f"{percent('other characters of theirs too', 20, 1):.1f}% for a network that saw other "
            f"characters of them, apart {points([strangers])}; to hold, surely no more than 2",
            word([strangers[0] + 2 * strangers[1] <= 2]),
        ),
    ),
    (
        own(1),
        "section 3.1; table 1",
        (
            "with the cosine times 10, ahead among twenty from one and from five: "
            + points(over_scaled),
            word(clearly(gap) for gap in over_scaled),
        ),
    ),
    (own(2), "sections 2.6 and 3.1", NOTHING),
    (own(3), "sections 2.6 and 3.1", NOTHING),
    (
        ("Euclidean distance is much better than cosine", *NOTHING),
        "sections 2.6 and 3.2; figure 2",
        (
            "on characters, not photos, ahead among twenty from one and from five: "
            + points(over_cosine),
            word(clearly(gap) for gap in over_cosine),
        ),
    ),
    (("It does best on small photos of 100 things", *NOTHING), "section 3.2; table 2", NOTHING),
    (
        ("With descriptions in place of examples it names birds it never saw", *NOTHING),
        "abstract; section 3.3; table 3",
        NOTHING,
    ),
]
main_claims = pd.DataFrame(
    [(claim, where, *here, *beyond) for (claim, *here), where, beyond in MAIN],
    columns=["main claim", "where", "on its own setup", "there", "beyond it", "beyond"],
)
main_claims
