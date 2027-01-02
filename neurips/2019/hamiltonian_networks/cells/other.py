# @name The same without noise, and with friction
# @timeout 1800
def rubbed(state):
    """The pendulum again, with friction that takes a fifth of the momentum in each unit of time."""
    slopes = TRUE_SLOPES["pendulum"](state)
    return slopes - 0.2 * np.stack([np.zeros_like(state[..., 1]), state[..., 1]], -1)


def rubbed_runs(rng):
    states = follow(rubbed, some_starts(rng, "pendulum", 25), 3.0, 880, 45)
    return (states + 0.1 * rng.standard_normal(states.shape)).reshape(-1, 2), rubbed(
        states
    ).reshape(-1, 2)


SETTINGS = {
    ("spring", "no noise"): lambda rng: watched(rng, "spring", 0.0)[:2],
    ("pendulum", "no noise"): lambda rng: watched(rng, "pendulum", 0.0)[:2],
    ("pendulum", "friction"): rubbed_runs,
}
other_rows = []
for (system, setting), draw in SETTINGS.items():
    x, slopes = (
        np.stack(part) for part in zip(*(draw(np.random.default_rng(s)) for s in range(STARTS)))
    )
    begin = some_starts(np.random.default_rng(100), system, RUNS)
    rule = rubbed if setting == "friction" else TRUE_SLOPES[system]
    truth = follow(rule, begin, SPAN, 4000, 201)
    longer = STRETCH if setting == "friction" else 1.0
    for kind in ("direct", "Hamiltonian"):
        net, _ = learn_all(kind, x, slopes, STEPS, None, 1e-4)
        path = run_all(kind, net, begin, SPAN * longer, 4000, 201)
        energy = ENERGY[system]
        astray = (energy(path[..., 0], path[..., 1]) - energy(truth[..., 0], truth[..., 1])) ** 2
        other_rows.append(
            {
                "system": system,
                "setting": setting,
                "network": kind,
                "energy off by": astray.mean(),
                "place off by, at the end": ((path - truth)[:, :, -1] ** 2).mean(),
            }
        )
other_table = pd.DataFrame(other_rows)
other_table
