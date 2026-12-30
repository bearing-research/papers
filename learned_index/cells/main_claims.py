# @name The main claims, tested
NOTHING = ("", "not tested")
own = [*zip(claims["here"], claims["verdict"], strict=True)]
over_table = apart["learned over plain table"][SETS]
UNSEEN = "edit times, last tenth not seen"

MAIN = [
    (
        "A learned index finds keys faster than a B-tree made for the processor's cache",
        "abstract, section 3.7; its figure 4",
        own[0],
        (
            "against a plain table on the key's leading bits, no larger: "
            + listed(over_table, 2)
            + " times as fast",
            word([(over_table >= 1.1).sum() >= 2]),
        ),
    ),
    (
        "It is at least ten times smaller",
        "abstract, section 3.7; its figure 4",
        own[1],
        (
            "smaller by: " + times_smaller(small[[FAR]]),
            word([small[FAR] >= 10]),
        ),
    ),
    (
        "A hybrid is never worse than a B-tree",
        "section 3.3",
        own[2],
        (
            f"with 100 keys far away: {hybrid_share[FAR]:.2f} of the B-tree's time",
            word([hybrid_share[FAR] <= 1.1]),
        ),
    ),
    (
        "A model makes a better hash function, with fewer keys that share a slot",
        "section 4.2; its figure 8",
        own[3],
        (
            "next to a random hash: " + fewer_or_more(fewer[[UNSEEN]]),
            word([fewer[UNSEEN] > 0]),
        ),
    ),
    (
        "A learned Bloom filter needs less memory",
        "section 5.2; its figure 10",
        own[4],
        (
            "links on Hacker News, at a target of 1%: "
            f"{filters.loc[1.0, 'learned, wrong on Hacker News, %']:.2f}% taken for phishing",
            word([filters.loc[1.0, "learned, wrong on Hacker News, %"] <= 2]),
        ),
    ),
    (
        "For keys that are texts the gain is smaller",
        "section 3.7.2; its figure 6",
        NOTHING,
        NOTHING,
    ),
]
main_claims = pd.DataFrame(
    [(claim, where, *here, *beyond) for claim, where, here, beyond in MAIN],
    columns=["main claim", "where", "on its own setup", "there", "beyond it", "beyond"],
)
main_claims
