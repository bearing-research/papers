# @name The main claims, tested
NOTHING = ("", "not tested")
told = {s: followed.loc[(s, "acceleration"), "energy off by"] for s in SYSTEMS}
told["two bodies"] = two.loc["acceleration", "energy off by, millionths"]
ours = {s: followed.loc[(s, "Hamiltonian"), "energy off by"] for s in SYSTEMS}
ours["two bodies"] = two.loc["Hamiltonian", "energy off by, millionths"]
other = other_table.set_index(["setting", "system", "network"])
quiet = {
    s: [other.loc[("no noise", s, name), "place off by, at the end"] for name in KINDS[:2]]
    for s in SYSTEMS
}
rubbing = [other.loc[("friction", "pendulum", name), "energy off by"] for name in KINDS[:2]]
WHERE = (
    "section 3.2; table 1",
    "abstract; section 3.2; table 1",
    "section 3.2; figure 2",
    "section 3.2; figure 2",
    "section 4.2; table 1",
    "section 3.2; table 1",
    "abstract; section 5; table 1; figure 4",
    "abstract; section 6",
)
BEYOND = {
    1: (
        "next to a network told only that places move with the momentum: its energy error is "
        + ", ".join(f"{told[s] / ours[s]:,.0f} times as large ({s})" for s in told),
        word(ours[s] <= told[s] / 2 for s in told),
    ),
    2: (
        "with no noise on what it learns from: "
        + "; ".join(f"{s} {mine:.1g} and {theirs:.1g}" for s, (theirs, mine) in quiet.items()),
        word(mine <= theirs / 2 for theirs, mine in quiet.values()),
    ),
    3: (
        "with friction, is its energy still no worse than the direct network's? off by "
        f"{rubbing[1]:.2f} and {rubbing[0]:.3f}",
        word([rubbing[1] <= rubbing[0]]),
    ),
    7: (
        "does that take a Hamiltonian? the direct network comes back as well, off by "
        f"{back_off['direct']:.0e}; only the size of a patch of starts is special",
        word([back_off["direct"] > 1e-3]),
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
