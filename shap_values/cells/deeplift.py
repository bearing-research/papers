# @name DeepLIFT, before and after
def per(change, by):
    """One change for each unit of another, and 0 where there is none."""
    return jnp.where(jnp.abs(by) > 1e-7, change / jnp.where(by == 0, 1, by), 0)


@partial(jax.jit, static_argnames="nearer")
def deeplift(net, x, goal, nearer):
    """The credit of each pixel for a mix `goal` of the ten scores, against a black picture. It goes
    back through the network once, and shares each layer's change among its inputs. `nearer` is the
    later version, which at the dense layer averages two orders, as Shapley's values do."""
    into, given = steps_through(net, x)
    into_black, given_black = steps_through(net, jnp.zeros_like(x))
    worth = jnp.broadcast_to(net[-1][0] @ goal, (len(x), 128))
    for depth in (2, 1, 0):
        weights = net[depth][0]
        before, black = into[depth], into_black[depth]
        z, z_black = given[depth], given_black[depth]
        bend = jax.nn.relu
        if depth == 2 and nearer:
            part = (before - black).reshape(len(x), -1)[:, :, None] * weights
            up, down = jnp.maximum(part, 0).sum(axis=1), jnp.minimum(part, 0).sum(axis=1)
            rise = (bend(z_black + up) - bend(z_black) + bend(z) - bend(z_black + down)) / 2
            fall = (bend(z_black + down) - bend(z_black) + bend(z) - bend(z_black + up)) / 2
            for_up, for_down = worth * per(rise, up), worth * per(fall, down)
            chosen = jnp.where(part > 0, for_up[:, None], for_down[:, None])
            worth = (weights * chosen).sum(axis=2).reshape(before.shape)
        else:
            worth = worth * per(bend(z) - bend(z_black), z - z_black)
            back = jax.vjp(lambda a, w=weights: through(w, a), before)[1]
            worth = back(worth)[0]
    return worth * x


@jax.jit
def lean(net, x):
    """How much more a network leans to 8 than to 3: the log of the odds between them."""
    both = scores(net, x)
    return both[:, 8] - both[:, 3]


GOAL = jnp.zeros(10).at[8].set(1).at[3].set(-1)
eights = x[np.random.default_rng(1).choice(np.flatnonzero(y == 8), 20, replace=False)]
quick = {
    name: np.array([deeplift(net, eights, GOAL, nearer) for net in networks])
    for name, nearer in (("first DeepLIFT", False), ("new DeepLIFT", True))
}
whole = np.array([lean(net, eights) - lean(net, jnp.zeros_like(eights)) for net in networks])
pd.DataFrame(
    [
        {
            "method": name,
            "the credit adds up to the whole, off by at most": float(
                np.abs(credit.sum((2, 3, 4)) - whole).max()
            ),
        }
        for name, credit in quick.items()
    ]
)
