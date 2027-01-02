# @name Follow them for a long time
SPAN, RUNS = 20.0, 15
STRETCH = 1.09  # the authors' remedy: noise on the inputs makes every learned slope too small


def run(kind, net, state, span, steps, shown):
    """Where the learned slopes lead from some states, at evenly spaced moments."""
    every, size = steps // (shown - 1), span / steps
    look = lambda s: slopes_by(kind, net, s)

    def one(state, _):
        a = look(state)
        b = look(state + size / 2 * a)
        c = look(state + size / 2 * b)
        d = look(state + size * c)
        return state + size / 6 * (a + 2 * b + 2 * c + d), None

    def stretch(state, _):
        state, _ = jax.lax.scan(one, state, None, every)
        return state, state

    _, path = jax.lax.scan(stretch, state, None, shown - 1)
    return jnp.concatenate([state[None], path]).swapaxes(0, 1)


def run_all(kind, nets, state, *settings):
    """In double precision, for every start of a network."""
    with jax.enable_x64(True):
        exact = jax.tree.map(lambda x: jnp.asarray(np.asarray(x), jnp.float64), nets)
        go = jax.jit(
            jax.vmap(lambda net: run(kind, net, jnp.asarray(state, jnp.float64), *settings))
        )
        return np.asarray(go(exact))


PACES = (1.0, 1.03, 1.06, STRETCH, 1.12)
paths, run_rows = {}, []
for system, energy in ENERGY.items():
    begin = some_starts(np.random.default_rng(100), system, RUNS)
    truth = follow(TRUE_SLOPES[system], begin, SPAN, 4000, 201)
    paths[system, "true"] = truth
    for kind in KINDS:
        at_pace = {
            pace: run_all(kind, nets[system, kind], begin, SPAN * pace, 4000, 201) for pace in PACES
        }
        paths[system, kind] = path = at_pace[STRETCH]
        astray = (energy(path[..., 0], path[..., 1]) - energy(truth[..., 0], truth[..., 1])) ** 2
        missed = {pace: ((p - truth)[:, :, -1] ** 2).mean((1, 2)) for pace, p in at_pace.items()}
        for start in range(STARTS):
            run_rows.append(
                {
                    "system": system,
                    "network": kind,
                    "start": start,
                    "energy off by": astray[start].mean(),
                    "place off by, at the end": missed[STRETCH][start],
                    "the same at its best pace": min(m[start] for m in missed.values()),
                }
            )
run_table = pd.DataFrame(run_rows)
run_table.groupby(["system", "network"], sort=False).mean().drop(columns="start").reset_index()
