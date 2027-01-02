# @name There and back again
def there_and_back(kind, net, state):
    """How far from its start a path ends that runs 20 units of time there and as many back, and how
    much a small patch of starts has grown on the way there."""
    ahead = lambda s: run(kind, net, s[None], SPAN, 4000, 2)[0, -1]
    end = ahead(state)
    back = run(kind, net, end[None], -SPAN, 4000, 2)[0, -1]
    return jnp.linalg.norm(back - state), jnp.abs(jnp.linalg.det(jax.jacfwd(ahead)(state)))


back_rows = []
for system in ENERGY:
    begin = some_starts(np.random.default_rng(100), system, RUNS)
    for kind in KINDS:
        with jax.enable_x64(True):
            exact = jax.tree.map(
                lambda x: jnp.asarray(np.asarray(x), jnp.float64), nets[system, kind]
            )
            each = jax.vmap(
                jax.vmap(lambda n, s, kind=kind: there_and_back(kind, n, s), (None, 0)), (0, None)
            )
            missed, grown = (
                np.asarray(x) for x in jax.jit(each)(exact, jnp.asarray(begin, jnp.float64))
            )
        back_rows.append(
            {
                "system": system,
                "network": kind,
                "back at the start, at worst off by": missed.max(),
                "a patch grows, at least": grown.min(),
                "a patch grows, at most": grown.max(),
            }
        )
back_table = pd.DataFrame(back_rows)
back_table
