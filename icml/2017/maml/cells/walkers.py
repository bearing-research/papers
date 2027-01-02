# @name Walk to a place that nobody tells you
class Walks(NamedTuple):
    """The settings of the authors' code, but for the first step and the rounds."""

    tasks: int = 40  # places in each round
    walks: int = 20  # tries at each place before a step, and after it
    length: int = 100
    step: float = 0.1
    learns: bool = True  # False: one start for all places, without a step
    rounds: int = 60
    trust: float = 0.01  # how far the walkers may change in a round


def fresh_walker(key):
    return fresh_net(key, (2, 100, 100, 2)), jnp.zeros(2)  # where to go, and how surely


def heading(weights, at):
    for w, b in weights[0][:-1]:
        at = jax.nn.relu(at @ w + b)
    w, b = weights[0][-1]
    return at @ w + b


def try_out(weights, goal, key, how):
    """Many walks from the middle. The reward at each step is minus the distance to the goal, which
    the walker is not told. A walk ends when it gets there."""

    def a_step(state, noise):
        at, going = state
        move = heading(weights, at) + jnp.exp(weights[1]) * noise
        new = at + 0.1 * jnp.clip(move, -1, 1)
        away = new - goal[None]
        far = jnp.sqrt((away**2).sum(-1) + 1e-12)
        still = going * (jnp.abs(away) >= 0.01).any(-1)
        return (jnp.where(going[:, None] > 0, new, at), still), (at, move, -far * going, going)

    noise = jax.random.normal(key, (how.length, how.walks, 2))
    begin = (jnp.zeros((how.walks, 2)), jnp.ones(how.walks))
    return jax.lax.scan(a_step, begin, noise)[1]


def worth(at, reward, going):
    """How much better each move went than a simple guess from the place and the time."""

    def back(total, now):
        total = now + 0.99 * total
        return total, total

    total = jax.lax.scan(back, jnp.zeros(reward.shape[1]), reward, reverse=True)[1]
    time = jnp.broadcast_to(jnp.arange(len(at))[:, None, None] / 100, (*at.shape[:2], 1))
    known = jnp.concatenate([at, at**2, time, time**2, time**3, jnp.ones_like(time)], -1)
    known = (known * going[..., None]).reshape(-1, known.shape[-1])
    guess = jnp.linalg.solve(
        known.T @ known + 1e-5 * jnp.eye(known.shape[1]), known.T @ total.ravel()
    )
    better = (total.ravel() - known @ guess).reshape(total.shape)
    middle = (better * going).sum() / going.sum()
    spread = jnp.sqrt((((better - middle) * going) ** 2).sum() / going.sum())
    return jax.lax.stop_gradient((better - middle) / (spread + 1e-8) * going)


def chance(weights, at, move):
    """The logarithm of how likely a move was, up to a constant."""
    away = (move - heading(weights, at)) / jnp.exp(weights[1])
    return -0.5 * (away**2).sum(-1) - weights[1].sum()


def step_from(weights, tried, step):
    at, move, reward, going = tried
    good = worth(at, reward, going)

    def loss(weights):
        return -(chance(weights, at, move) * good).sum() / going.sum()

    return jax.tree.map(lambda w, s: w - step * s, weights, jax.grad(loss)(weights))


def apart(old, new, at, going):
    """How different two walkers are in the same places (Kullback-Leibler)."""
    a, b = jnp.exp(old[1]), jnp.exp(new[1])
    gap = (heading(old, at) - heading(new, at)) ** 2
    each = (new[1] - old[1] + (a**2 + gap) / (2 * b**2) - 0.5).sum(-1)
    return (each * going).sum() / going.sum()


@partial(jax.jit, static_argnums=1)
def teach_walker(key, how):
    """The paper's way: the slope through each walker's own step, and a change of the start just as
    large as trust allows (TRPO)."""
    first, key = jax.random.split(key)
    start, shape = jax.flatten_util.ravel_pytree(fresh_walker(first))

    def moved(flat, before):
        weights = shape(flat)
        return step_from(weights, before, how.step) if how.learns else weights

    def a_round(flat, key):
        places, one, other = jax.random.split(key, 3)
        goals = jax.random.uniform(places, (how.tasks, 2), minval=-0.5, maxval=0.5)
        one, other = jax.random.split(one, how.tasks), jax.random.split(other, how.tasks)
        before = jax.vmap(lambda g, k: try_out(shape(flat), g, k, how))(goals, one)
        olds = jax.vmap(lambda some: moved(flat, some))(before)
        after = jax.vmap(lambda w, g, k: try_out(w, g, k, how))(olds, goals, other)
        at, move, reward, going = after
        good = jax.vmap(worth)(at, reward, going)

        def gain_and_change(flat):
            def one(old, before, at, move, going, good):
                new = moved(flat, before)
                likelier = jnp.exp(chance(new, at, move) - chance(old, at, move))
                return (likelier * good).sum() / going.sum(), apart(old, new, at, going)

            gain, change = jax.vmap(one)(olds, before, at, move, going, good)
            return gain.mean(), change.mean()

        slope = jax.grad(lambda f: gain_and_change(f)[0])(flat)
        change_slope = jax.grad(lambda f: gain_and_change(f)[1])
        _, bend = jax.linearize(change_slope, flat)
        way, _ = jax.scipy.sparse.linalg.cg(lambda v: bend(v) + 1e-2 * v, slope, maxiter=10)
        way = way * jnp.sqrt(2 * how.trust / jnp.maximum(way @ bend(way), 1e-12))
        sizes = 0.8 ** jnp.arange(15)
        gains, changes = jax.lax.map(lambda size: gain_and_change(flat + size * way), sizes)
        fine = (gains > gain_and_change(flat)[0]) & (changes <= how.trust)
        size = jnp.where(fine.any(), sizes[jnp.argmax(fine)], 0.0)
        return flat + size * way, (reward.sum(1).mean(), size)

    flat, seen = jax.lax.scan(a_round, start, jax.random.split(key, how.rounds))
    return shape(flat), seen


@partial(jax.jit, static_argnums=(1,))
def adapting(weights, how, step, places=100, steps=4, seed=5):
    """What new places bring after each step: the total reward of a walk, on average."""

    def one(key):
        place, key = jax.random.split(key)
        goal = jax.random.uniform(place, (2,), minval=-0.5, maxval=0.5)

        def a_step(weights, now):
            n, key = now
            tried = try_out(weights, goal, key, how)
            size = jnp.where(n == 0, step, step / 2)
            return step_from(weights, tried, size), tried[2].sum(0).mean()

        return jax.lax.scan(a_step, weights, (jnp.arange(steps), jax.random.split(key, steps)))[1]

    return jax.lax.map(one, jax.random.split(jax.random.key(seed), places), batch_size=20)
