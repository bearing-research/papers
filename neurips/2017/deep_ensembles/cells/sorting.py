# @name Teach them the digits
# @timeout 7200
MANY = (1, 5, 10)


def measures(chance, y):
    """Percent told wrong, the log score and the Brier score. Low is good for all three."""
    right = np.eye(10)[y]
    told = np.clip(chance[np.arange(len(y)), y], 1e-12, 1)
    return {
        "wrong": 100 * np.mean(chance.argmax(axis=1) != y),
        "surprise": -np.log(told).mean(),
        "Brier": ((chance - right) ** 2).mean(),
    }


def unsure(chance):
    """The entropy of what is said: 0 when sure of one class, 2.3 when all ten are even."""
    return -(chance * np.log(np.clip(chance, 1e-12, 1))).sum(axis=1)


def drops_by(taught, x, drop, passes, key):
    """One network's average answer over passes with other numbers dropped each time."""
    net, even = taught
    keys = jax.random.split(key, passes)
    said = jax.lax.map(lambda k: jax.nn.softmax(sort(net, x, even, k, drop)[0]), keys)
    return said.mean(axis=0)


def groups(x, y, asked, seed=0, epochs=10):
    """Average answers of 1, 5 and 10 networks, or passes, to each set of pictures in `asked`.
    Every group has its own networks."""
    out = []
    for n, (way, count) in enumerate({"plain": 20, "pushed": 10, "noise": 10}.items()):
        taught = teach(x, y, jax.random.key(seed + n), way, 0.0, epochs, count)
        said = [np.asarray(chances(taught, some)) for some in asked]
        for many in MANY:
            for first in range(0, count, many):
                some = [one[first : first + many].mean(axis=0) for one in said]
                out.append((way, many, first // many, some))
    for n, drop in enumerate((0.1, 0.5)):
        taught = teach(x, y, jax.random.key(seed + 10 + n), "plain", drop, epochs, 4)
        for repeat in range(4):
            one = jax.tree.map(lambda w, repeat=repeat: w[repeat], taught)
            for many in MANY:
                key = jax.random.key(100 * repeat + many)
                some = [np.asarray(drops_by(one, some, drop, many, key)) for some in asked]
                out.append((f"dropout {drop}", many, repeat, some))
    return out


on_digits = groups(*digits, (new_digits[0], letters, new_clothes[0]))
