# @name Two ways to bend a cloud of points
def fresh_planar(key, layers):
    """A stack of planar flows: each pushes the points along one direction, by a bump across
    another."""
    a, b, c = jax.random.split(key, 3)
    return (
        0.1 * jax.random.normal(a, (layers, 2)),
        jax.random.normal(b, (layers, 2)),
        jax.random.normal(c, (layers,)),
    )


def planar(net, x):
    """Where the points end up, and the log of how much room each gained."""

    def one(now, layer):
        x, room = now
        push, across, shift = layer
        along = across @ push  # kept above -1, or the layer could not be undone
        push = push + (jax.nn.softplus(along) - 1 - along) * across / (across @ across + 1e-8)
        bump = jnp.tanh(x @ across + shift)
        room = room + jnp.log(jnp.abs(1 + (1 - bump**2) * (across @ push)) + 1e-8)
        return (x + bump[:, None] * push, room), None

    return jax.lax.scan(one, (x, jnp.zeros(len(x))), net)[0]


def fresh_wide(key, width):
    """A small network that gives, for each time, the pushes of `width` bumps at once."""
    return dense(key, (1, 32, 32, 6 * width))


def drift(state, time, net):
    """How points move at this time, and how fast the room around each grows: only the sum of the
    slopes along each direction is needed, and no determinant."""
    x = state[0]
    told = through(net, jnp.array([time])).reshape(6, -1)
    push, across, shift, gate = told[:2], told[2:4], told[4], jax.nn.sigmoid(told[5])
    bump = jnp.tanh(x @ across + shift)
    grows = (1 - bump**2) @ ((push * across).sum(0) * gate)
    return (bump * gate) @ push.T, grows


def flowed(net, x, backward_in_time=False, tolerance=1e-4):
    begin, end = (1.0, 0.0) if backward_in_time else (0.0, 1.0)
    return flow(drift, (x, jnp.zeros(len(x))), begin, end, tolerance, (net,))


def bell(x):
    """The log of how likely a point is under the plain cloud both start from."""
    return -0.5 * (x**2).sum(axis=-1) - jnp.log(2 * jnp.pi)


def best_of(found):
    """The run with the lowest loss, which comes first in each. One that ran away does not count."""
    return min((one for one in found if np.isfinite(one[0])), key=lambda one: one[0])


# The ways by name: how each starts, and how it moves points.
BENDERS = {"planar layers": (fresh_planar, planar), "continuous": (fresh_wide, flowed)}
