# @name Without learning to learn
# @timeout 3600
def ordinary(drawings, rounds=3_000, at_once=128):
    """A network of the same shape that just learns to name every character, each quarter turn of
    it as one more."""
    kinds = 4 * len(drawings)
    how = Lesson(kinds=kinds)
    adam = optax.adam(optax.cosine_decay_schedule(2e-3, rounds))

    @jax.jit
    def teach(weights, key):
        def a_round(state, key):
            weights, memory = state
            which, person = jax.random.split(key)
            which = jax.random.randint(which, (at_once,), 0, kinds)
            person = jax.random.randint(person, (at_once,), 0, 20)
            some = drawings[which // 4, person]
            turned = jnp.stack([jnp.rot90(some, k, (1, 2)) for k in range(4)])
            some = turned[which % 4, jnp.arange(at_once)]
            slope = jax.grad(surprise)(weights, some, which)
            change, memory = adam.update(slope, memory)
            return (optax.apply_updates(weights, change), memory), None

        return jax.lax.scan(a_round, (weights, adam.init(weights)), jax.random.split(key, rounds))[
            0
        ]

    # The authors' large last layer would get in the way of naming so many.
    body, (last, bias) = fresh_reader(jax.random.key(0), how)
    return teach((body, (last / 100, bias)), jax.random.key(1))[0][0]


def by_nearest(view, drawings, how, tasks=600, seed=1):
    """The same new tasks. The answer is the nearest character, by the average of what was shown."""

    @jax.jit
    def one(key):
        (shown, _), (x, which) = draw_task(key, drawings, how, 20 - how.shown)
        seen = view(jnp.concatenate([shown, x]))
        seen, asked_of = seen[: len(shown)], seen[len(shown) :]
        middles = jnp.stack([seen[jnp.arange(how.kinds) * how.shown + n] for n in range(how.shown)])
        middles = middles.mean(0)
        middles = middles / jnp.linalg.norm(middles, axis=1, keepdims=True)
        return ((asked_of @ middles.T).argmax(1) == which).mean()

    return 100 * jax.lax.map(one, jax.random.split(jax.random.key(seed), tasks), batch_size=20)


body = ordinary(old)
views = {
    "nearest in ink": lambda x: x.reshape(len(x), -1) / jnp.linalg.norm(x, axis=(1, 2))[:, None],
    "nearest in what an ordinary network sees": lambda x: features(body, x),
}
simple = pd.DataFrame(
    [
        {"way": name, "shown": shown, "named right, %": float(some.mean())}
        for name, view in views.items()
        for shown in (1, 5)
        for some in [by_nearest(view, new, Lesson(shown=shown))]
    ]
)
simple.round(1)
