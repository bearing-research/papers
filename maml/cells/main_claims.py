# @name The main claims, tested
NOTHING = ("", "not tested")
WHERE = (
    "section 5.1; figures 2 and 3",
    "section 5.1; figure 3",
    "section 5.1; figure 2",
    "section 5.2; table 1",
    "section 5.2; table 1",
    "section 5.2; table 1",
    "section 5.3; figure 4; table 4",
    "sections 5.2 and 5.3; table 1; figure 5",
)
plain_view = simple.set_index(["way", "shown"])["named right, %"]
ink, seen = (plain_view[view, 1] for view in views)
last = mean[f"{once}, only the last layer learns"]
light = f"{once}, no second derivatives"
faster = seconds[once] / seconds[light]
BEYOND = {
    0: (
        f"is it fast learning, or good features: {last:.1f}% of characters when only the last "
        f"layer learns, {one:.1f}% when all do",
        word([last >= one - 1]),
    ),
    3: (
        f"is it better than an ordinary network and the nearest character: {one:.1f}% against "
        f"{seen:.1f}%, and {ink:.1f}% in ink alone",
        word([one >= seen + 1]),
    ),
    5: (
        f"on characters: {mean[light]:.1f}% right without them, {one:.1f}% with them, and "
        f"{faster:.1f} times as fast",
        word([mean[light] >= one - 1, faster >= 1.25]),
    ),
}
main_claims = pd.DataFrame(
    [
        (says, where, here, there, *BEYOND.get(n, NOTHING))
        for n, ((says, here, there), where) in enumerate(
            zip(claims.itertuples(index=False), WHERE, strict=True)
        )
    ],
    columns=["main claim", "where", "on its own setup", "there", "beyond it", "beyond"],
)
main_claims
