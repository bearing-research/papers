# @name Did it find where the points come from?
@partial(jax.jit, static_argnames=("rules", "shape", "count"))
def farness(rules, shape, maker, key, count):
    """How far made points are from as many real ones, beside how far two sets of real ones are.
    Both are averages over 20 draws. The more points, the smaller a difference shows."""

    def one(key):
        first, second, third = jax.random.split(key, 3)
        real = shape(first, count)
        return apart(real, make(rules, maker, second, count)), apart(real, shape(third, count))

    made, real = jax.lax.map(one, jax.random.split(key, 20))
    return made.mean() / real.mean()


@partial(jax.jit, static_argnames=("rules", "shape", "steps"))
def fresh_judge(rules, shape, maker, key, steps=3000):
    """Teach a judge from nothing on made and real points. How many new ones does it get right?"""

    def both(key):
        one, other = jax.random.split(key)
        return shape(one, 2048), make(rules, maker, other, 2048)

    def step(state, key):
        drawn, dropped = jax.random.split(key)
        slope = jax.grad(partial(judge_loss, rules))(state[0], *both(drawn), dropped)
        return adam(state, slope, 0.001), None

    begin, learn, test = jax.random.split(key, 3)
    sizes = (maker[-1][1].size, 128, 128, 1)
    net = jax.lax.scan(step, ready(small_layers(begin, sizes)), jax.random.split(learn, steps))[0][
        0
    ]
    real, made = jax.lax.map(both, jax.random.split(test, 20))
    right = (judge(rules, net, real.reshape(-1, real.shape[-1])) > 0).mean()
    return 100 * (right + (judge(rules, net, made.reshape(-1, made.shape[-1])) < 0).mean()) / 2


def said(rules, shape, maker, net, key):
    """The judge's average answer to real and to made points, and how far from one half its answers
    are."""
    one, other = jax.random.split(key)
    many = shape(one, 20000), make(rules, maker, other, 20000)
    says = [jax.nn.sigmoid(judge(rules, net, some)) for some in many]
    return [float(some.mean()) for some in says] + [float(abs(jnp.stack(says) - 0.5).mean())]


COUNTS = (1000, 5000)
fits = []
for name, shape in SHAPES.items():
    rules = POINTS
    makers, judges, _ = small_games[name]
    for n in range(STARTS):
        maker, net = (jax.tree.map(lambda w, n=n: w[n, -1], one) for one in (makers, judges))
        key = jax.random.key(100 + n)
        far = {count: float(farness(rules, shape, maker, key, count)) for count in COUNTS}
        to_real, to_made, off = said(rules, shape, maker, net, key)
        fits.append(
            {
                "points": name,
                "start": n + 1,
                "times as far as real, 1,000 points": far[1000],
                "with 5,000": far[5000],
                "says of real": to_real,
                "says of made": to_made,
                "off one half by": off,
                "a fresh judge is right on, %": float(fresh_judge(rules, shape, maker, key)),
            }
        )
fits = pd.DataFrame(fits)
fits.round(2)
