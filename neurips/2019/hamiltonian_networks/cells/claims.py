# @name What the paper says, checked
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    if not marks:
        raise ValueError("nothing was checked")
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


SYSTEMS = tuple(ENERGY)
fitted = loss_table.groupby(["system", "network"]).mean()
followed = run_table.groupby(["system", "network"]).mean()
two = body_table.groupby("network").mean()
seen = film_table.groupby("network").mean()


def times(table, column, system=None):
    """The Hamiltonian network's error as a share of the direct one's."""
    ours, theirs = (
        table.loc[(system, name) if system else name, column] for name in ("Hamiltonian", "direct")
    )
    return ours / theirs


def kept_against_energy(net, states, energy):
    """Over some states, what the network learned to keep against the energy: how well they go
    together, and how much the one rises with the other."""
    learned = np.asarray(through(net, single(states)))[:, 0]
    return np.corrcoef(learned, energy)[0, 1], np.polyfit(energy, learned, 1)[0]


matches = {
    system: [
        kept_against_energy(
            jax.tree.map(lambda x, s=start: x[s], net), states[start], energy(states[start])
        )
        for start in range(len(states))
    ]
    for system, net, states, energy in (
        *(
            (
                name,
                nets[name, "Hamiltonian"],
                data[name][2],
                lambda s, e=ENERGY[name]: e(s[:, 0], s[:, 1]),
            )
            for name in SYSTEMS
        ),
        ("two bodies", body_nets["Hamiltonian"], parts["test"], energy_of_two),
    )
}
losses_near = [times(fitted, c, s) for s in SYSTEMS for c in ("test loss", "halfway")]
energy_shares = [times(followed, "energy off by", system) for system in SYSTEMS]
place_shares = [times(followed, "place off by, at the end", system) for system in SYSTEMS]
back_off = back_table.groupby("network")["back at the start, at worst off by"].max()
claims = pd.DataFrame(
    [
        (
            "It learns as well as a network that gives the slopes directly, and as fast",
            "; ".join(
                f"{s}: test loss {fitted.loc[(s, 'Hamiltonian'), 'test loss']:.4f} and "
                f"{fitted.loc[(s, 'direct'), 'test loss']:.4f}"
                for s in SYSTEMS
            )
            + "; halfway too they are level",
            word(abs(share - 1) <= 0.1 for share in losses_near),
        ),
        (
            "Over a long run it keeps the energy far better",
            "; ".join(
                f"{s}: off by {followed.loc[(s, 'Hamiltonian'), 'energy off by']:.5f} and "
                f"{followed.loc[(s, 'direct'), 'energy off by']:.3f}"
                for s in SYSTEMS
            ),
            word([energy_shares[0] <= 0.1, energy_shares[1] <= 0.75]),
        ),
        (
            "The direct network drifts away from the truth, the Hamiltonian one slowly or not at all",
            "; ".join(
                f"{words}: "
                + ", ".join(
                    f"{s} {followed.loc[(s, 'Hamiltonian'), column]:.2f} and "
                    f"{followed.loc[(s, 'direct'), column]:.2f}"
                    for s in SYSTEMS
                )
                for words, column in (
                    ("place and momentum off at time 20", "place off by, at the end"),
                    ("each at its best pace", "the same at its best pace"),
                )
            ),
            word(share <= 0.5 for share in place_shares),
        ),
        (
            "What it learns to keep is the energy, up to a constant",
            "; ".join(
                f"{s}: together {min(r for r, _ in pairs):.4f}, rises by "
                f"{min(k for _, k in pairs):.2f} to {max(k for _, k in pairs):.2f}"
                for s, pairs in matches.items()
            ),
            word(r > 0.99 and abs(k - 1) <= 0.1 for pairs in matches.values() for r, k in pairs),
        ),
        (
            "With two bodies its losses are ten times lower, its energy error thousands of times",
            f"test loss {1 / times(two, 'test loss, millionths'):.1f} times lower, energy error "
            f"{1 / times(two, 'energy off by, millionths'):,.0f} times",
            word(
                [
                    times(two, "test loss, millionths") <= 0.2,
                    times(two, "energy off by, millionths") <= 0.01,
                ]
            ),
        ),
        (
            "On a real pendulum it fits less well and keeps the energy better",
            "its data could not be had",
            "not tested",
        ),
        (
            "It learns from pictures, and keeps the energy there too",
            f"energy off by {seen.loc['Hamiltonian', 'energy off by']:.5f} and "
            f"{seen.loc['direct', 'energy off by']:.5f}; angle after 100 pictures "
            f"{seen.loc['Hamiltonian', 'angle off by, at the end']:.4f} and "
            f"{seen.loc['direct', 'angle off by, at the end']:.4f}",
            word(
                [
                    times(seen, "energy off by") <= 0.1,
                    times(seen, "angle off by, at the end") <= 0.5,
                ]
            ),
        ),
        (
            "It can be run backwards perfectly",
            f"20 units of time there and back: off by {back_off['Hamiltonian']:.0e} at worst",
            word([back_off["Hamiltonian"] <= 1e-3]),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
