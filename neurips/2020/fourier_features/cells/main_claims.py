# @name The main claims, tested
NOTHING = ("", "not tested")
WHERE = (
    "abstract; section 5; figure 3",
    "section 5; figure 3",
    "sections 4 and 5; figure 3",
    "section 5; figure 4",
    "section 5; figure 4",
    "section 6; table 1",
    "section 6; table 1",
    "section 6; table 1",
)
others = without_runs.groupby(["pictures", "how"])["score"].mean()
AGAIN = "the network, more points a step"
best_painted = {kind: max(*scores, others[kind, AGAIN]) for kind, scores in painted.items()}
BEYOND = {
    5: (
        "with four times as many points a step, do they beat a picture program's enlarging? "
        + "; ".join(
            f"{kind} {best_painted[kind]:.1f} and {others[kind, 'enlarged']:.1f}"
            for kind in all_pictures
        ),
        word(best_painted[kind] > others[kind, "enlarged"] for kind in all_pictures),
    ),
    6: (
        "is the network needed, or do the same waves added up do as well? "
        + "; ".join(
            f"{kind} {best:.1f} and {others[kind, 'the waves added up']:.1f}"
            for kind, best in {**best_painted, "heads": max(scan_scores)}.items()
        ),
        word(
            best > others[kind, "the waves added up"] + 1
            for kind, best in {**best_painted, "heads": max(scan_scores)}.items()
        ),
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
