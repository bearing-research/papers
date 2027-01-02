# @name Two bodies around each other
# @timeout 3600
BODY_RUNS, BODY_MOMENTS, BODY_STEPS = 1000, 50, 10_000


def pulled(state):
    """Places (x of both, y of both), then momenta. Each body has mass 1 and so has gravity."""
    place, momentum = state[..., :4], state[..., 4:]
    apart = place[..., [1, 0, 3, 2]] - place
    far = np.sqrt((apart[..., [0]] ** 2 + apart[..., [2]] ** 2))
    return np.concatenate([momentum, apart / far**3], -1)


def energy_of_two(state):
    far = np.hypot(state[..., 0] - state[..., 1], state[..., 2] - state[..., 3])
    return (state[..., 4:] ** 2).sum(-1) / 2 - 1 / far


def nearly_circling(rng, many):
    """The second body mirrors the first. Their speed is a circle's, give or take a twentieth."""
    place = rng.uniform(0.5, 1.5, (many, 2))
    far = np.linalg.norm(place, axis=1, keepdims=True)
    speed = place[:, ::-1] * [-1, 1] / (2 * far**1.5) * (1 + 0.05 * rng.standard_normal((many, 1)))
    first = np.concatenate([place, speed], 1)
    return np.stack([first, -first], -1).reshape(many, 8)


def watch_two(start):
    begin = nearly_circling(np.random.default_rng(start), BODY_RUNS)
    return follow(pulled, begin, 20.0, 1960, BODY_MOMENTS)


watched_two = np.stack([watch_two(start) for start in range(3)])
parts = {"test": watched_two[:, :200], "learn": watched_two[:, 200:]}
parts = {name: x.reshape(3, -1, 8) for name, x in parts.items()}
body_nets, body_rows = {}, []
begin = nearly_circling(np.random.default_rng(100), RUNS)
truth = follow(pulled, begin, 25.0, 5000, 251)
body_paths = {"true": truth}
for kind in KINDS:
    net, _ = learn_all(kind, parts["learn"], pulled(parts["learn"]), BODY_STEPS, 200)
    body_nets[kind] = net
    body_paths[kind] = run_all(kind, net, begin, 25.0, 5000, 251)
    missed = {
        name: jax.vmap(lambda n, a, b: off(kind, n, a, b))(net, single(x), single(pulled(x)))
        for name, x in parts.items()
    }
    astray = (energy_of_two(body_paths[kind]) - energy_of_two(truth)) ** 2
    for start in range(3):
        body_rows.append(
            {
                "network": kind,
                "start": start,
                "loss, millionths": 1e6 * float(missed["learn"][start]),
                "test loss, millionths": 1e6 * float(missed["test"][start]),
                "energy off by, millionths": 1e6 * astray[start].mean(),
            }
        )
body_table = pd.DataFrame(body_rows)
body_table.groupby("network", sort=False).mean().drop(columns="start").reset_index()
