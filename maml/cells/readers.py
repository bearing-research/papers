# @name Learn a new character from one drawing
class Lesson(NamedTuple):
    """A set of characters to tell apart, and how a start for it is learned."""

    kinds: int = 5
    shown: int = 1  # drawings of each to learn from
    asked: int = 1  # and to judge by, while the start is learned
    step: float = 0.4  # by the sum over the kinds, as in the authors' code
    steps: int = 1
    later: int = 3  # steps on characters never seen before
    tasks: int = 4  # in each round
    rounds: int = 60_000
    layers: str = "convolutions"  # or "plain"
    second: bool = True  # with second derivatives
    last_only: bool = False  # only the last layer learns


FLAT = (784, 256, 128, 64, 64)
WIDE = 64


def evenly(key, shape):
    """First numbers for a convolution of three by three, whose nine places are in one row."""
    widest = (6 / (shape[0] + 9 * shape[1])) ** 0.5
    return jax.random.uniform(key, shape, minval=-widest, maxval=widest)


def fresh_reader(key, how):
    """The first numbers are drawn as in the authors' code. With convolutions, those of the last
    layer are large."""
    keys = jax.random.split(key, 5)
    if how.layers == "plain":
        shapes = list(zip(FLAT, FLAT[1:], strict=False))
        draw = jax.nn.initializers.truncated_normal(0.01)
        last = draw(keys[4], (64, how.kinds))
    else:
        shapes, draw = [(9 * (WIDE if n else 1), WIDE) for n in range(4)], evenly
        last = jax.random.normal(keys[4], (64, how.kinds))
    body = [(draw(k, shape), jnp.zeros(shape[1])) for k, shape in zip(keys, shapes, strict=False)]
    return body, (last, jnp.zeros(how.kinds))


def leveled(x):
    """Batch normalization by the drawings at hand, without scales of its own to learn."""
    axes = tuple(range(x.ndim - 1))
    return (x - x.mean(axes)) / jnp.sqrt(x.var(axes) + 1e-3)


def patches(x):
    """Every second place with its eight neighbours, side by side: a convolution is then one
    multiplication, which processors like."""
    x = jnp.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    size = (x.shape[1] - 1) // 2
    return jnp.concatenate(
        [x[:, a : a + 2 * size : 2, b : b + 2 * size : 2] for a in range(3) for b in range(3)],
        axis=-1,
    )


def features(body, x):
    if body[0][0].shape[0] == 784:
        x = x.reshape(len(x), -1)
        for w, b in body:
            x = jax.nn.relu(leveled(x @ w) + b)
        return x
    x = x[..., None]
    for w, b in body:
        x = jax.nn.relu(leveled(patches(x) @ w) + b)
    return x.mean((1, 2))


def scores_for(weights, x):
    body, (w, b) = weights
    return features(body, x) @ w + b


def surprise(weights, x, which):
    scores = jax.nn.log_softmax(scores_for(weights, x))
    return -jnp.mean(jnp.take_along_axis(scores, which[:, None], 1))


def studied(weights, x, which, how, steps):
    """What a few steps on a few drawings make of a start. As in the authors' code, what the
    leveling adds stays as it is."""
    last_size = how.kinds * how.step
    size = 0.0 if how.last_only else last_size
    for _ in range(steps):
        body, last = jax.grad(surprise)(weights, x, which)
        if not how.second:
            body, last = jax.lax.stop_gradient((body, last))
        weights = (
            [(w - size * s, b) for (w, b), (s, _) in zip(weights[0], body, strict=True)],
            jax.tree.map(lambda w, s: w - last_size * s, weights[1], last),
        )
    return weights


def draw_task(key, drawings, how, asked, turned=True):
    """A few characters, each turned by a quarter, a half or not at all, and drawings of each."""
    which, turn, people = jax.random.split(key, 3)
    which = jax.random.choice(which, len(drawings), (how.kinds,), replace=False)
    people = jax.vmap(lambda k: jax.random.permutation(k, 20)[: how.shown + asked])(
        jax.random.split(people, how.kinds)
    )
    some = drawings[which[:, None], people]
    turns = jax.random.randint(turn, (how.kinds,), 0, 4)
    some = jax.vmap(
        lambda one, n: jax.lax.switch(
            n, [partial(jnp.rot90, k=k, axes=(1, 2)) for k in range(4)], one
        )
    )(some, turns)
    names = jnp.repeat(jnp.arange(how.kinds)[:, None], how.shown + asked, 1)
    split = how.shown
    return (
        (some[:, :split].reshape(-1, 28, 28), names[:, :split].ravel()),
        (some[:, split:].reshape(-1, 28, 28), names[:, split:].ravel()),
    )


@partial(jax.jit, static_argnums=(2,))
def teach_reader(key, drawings, how):
    first, key = jax.random.split(key)
    weights = fresh_reader(first, how)
    adam = optax.adam(1e-3)

    def one(weights, key):
        learn_from, judge_by = draw_task(key, drawings, how, how.asked)
        return surprise(studied(weights, *learn_from, how, how.steps), *judge_by)

    def a_round(state, key):
        weights, memory = state
        keys = jax.random.split(key, how.tasks)
        slope = jax.grad(lambda w: jax.vmap(one, (None, 0))(w, keys).mean())(weights)
        change, memory = adam.update(slope, memory)
        return (optax.apply_updates(weights, change), memory), None

    keys = jax.random.split(key, how.rounds)
    return jax.lax.scan(a_round, (weights, adam.init(weights)), keys)[0][0]


@partial(jax.jit, static_argnums=(2, 3))
def right(weights, drawings, how, tasks=600, seed=1):
    """The share of drawings of new characters that are named right, for each task."""

    def one(key):
        learn_from, judge_by = draw_task(key, drawings, how, 20 - how.shown)
        learned = studied(weights, *learn_from, how, how.later)
        return (scores_for(learned, judge_by[0]).argmax(1) == judge_by[1]).mean()

    return 100 * jax.lax.map(one, jax.random.split(jax.random.key(seed), tasks), batch_size=20)
