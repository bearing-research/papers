# @name A learning rate for each table and each way
# @timeout 7200
KINDS = ("log score", "squares", "dropout")


def surprises(nets, kind, x, y, scale, drops=None, passes=1000):
    """For each split and setting: the surprise of the new rows, and the size of the misses. For
    dropout there is one for each of the NOISES."""
    if kind == "dropout":

        def judge(net, drop, x, y):
            middle, surprised = dropping(jax.tree.map(lambda w: w[0], net), drop, x, y, passes)
            return surprised, jnp.mean((y - middle) ** 2)

        over_drops = jax.vmap(judge, (0, 0, None, None))
        over_rates = jax.vmap(over_drops, (0, None, None, None))
        every = jax.jit(jax.vmap(over_rates, (0, None, 0, 0)))
        surprised, missed = every(nets, jnp.array(drops), x, y)
    else:

        def judge(nets, x, y):
            middle, variance = together(nets, kind, x)
            return surprise(middle, variance, y).mean(), jnp.mean((y - middle) ** 2)

        over_drops = jax.vmap(judge, (0, None, None))
        every = jax.jit(jax.vmap(jax.vmap(over_drops, (0, None, None)), (0, 0, 0)))
        surprised, missed = every(nets, x, y)
    surprised, missed = np.asarray(surprised, float), np.asarray(missed, float)
    size = (len(x),) + (1,) * (surprised.ndim - 1)
    # Back on the scale of the table itself.
    return surprised + np.log(np.asarray(scale)).reshape(size), np.sqrt(missed) * np.asarray(
        scale
    ).reshape((len(x),) + (1,) * (missed.ndim - 1))


def choose(name, kind, how_many=3):
    """The setting with the lowest surprise on a fifth of the rows to learn from, held back."""
    x, y, held, its_y, scale = splits(name, how_many, within=0.2)
    drops = DROPS if kind == "dropout" else (0.0,)
    nets = learn(name, kind, x, y, RATES, drops, nets=1 if kind == "dropout" else 5)
    found = surprises(nets, kind, held, its_y, scale, drops, passes=200)[0].mean(axis=0)
    found = np.where(np.isfinite(found), found, np.inf)
    at = np.unravel_index(found.argmin(), found.shape)
    best = {"rate": RATES[at[0]], "drop": drops[at[1]]}
    return best | ({"noise": int(at[2])} if kind == "dropout" else {})


chosen = {(name, kind): choose(name, kind) for name in TABLES for kind in KINDS}
pd.DataFrame([{"table": n, "taught by": k} | best for (n, k), best in chosen.items()])
