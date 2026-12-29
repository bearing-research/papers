# @name A network, and how it learns
BATCH = 128
MOST = 70  # passes over the pictures, at most


def whitened(pictures):
    """Each picture on its own, moved to a mean of 0 and a spread of 1, as in the paper."""
    values = pictures.astype("f4") / np.float32(255)
    values -= values.mean(axis=1, keepdims=True)
    floor = np.float32(pictures.shape[1] ** -0.5)
    return values / np.maximum(values.std(axis=1, keepdims=True), floor)


def outputs(layers, x):
    """What every layer gives; the last is the scores of the ten classes."""
    active = [x]
    for depth, (weights, offsets) in enumerate(layers):
        given = active[-1] @ weights + offsets
        active.append(np.maximum(given, 0) if depth < len(layers) - 1 else given)
    return active


def right(layers, x, y):
    """The share the network gets right, in %."""
    said = [outputs(layers, x[i : i + 5000])[-1].argmax(axis=1) for i in range(0, len(x), 5000)]
    return 100 * np.mean(np.concatenate(said) == y)


def learn(train, test, hidden, *, decay=0.0, until=99.0, seed=0):
    """Gradient descent, by the paper's recipe, until this % of the training pictures is right.

    The rate starts at 0.01 and shrinks by 5% after every pass, with a momentum of 0.9. decay is
    how hard every step pulls the weights toward zero. The result has a row for each pass.
    """
    (x, y), rng = train, np.random.default_rng(seed)
    sizes = [x.shape[1], *hidden, 10]
    layers = [
        (rng.normal(0, np.sqrt(2 / wide), (wide, high)).astype("f4"), np.zeros(high, "f4"))
        for wide, high in zip(sizes, sizes[1:], strict=False)
    ]
    speeds = [tuple(np.zeros_like(part) for part in layer) for layer in layers]
    history = []
    for step in range(MOST):
        rate, order = np.float32(0.01 * 0.95**step), rng.permutation(len(x))
        loss = correct = 0
        for start in range(0, len(x) - BATCH + 1, BATCH):
            rows = order[start : start + BATCH]
            active, wanted = outputs(layers, x[rows]), (np.arange(BATCH), y[rows])
            scores = active[-1] - active[-1].max(axis=1, keepdims=True)
            correct += np.sum(scores[wanted] == 0)
            miss = np.exp(scores)
            miss /= miss.sum(axis=1, keepdims=True)
            loss -= np.log(miss[wanted] + np.float32(1e-12)).sum()
            miss[wanted] -= 1
            miss /= np.float32(BATCH)
            for depth in range(len(layers) - 1, -1, -1):
                slopes = active[depth].T @ miss, miss.sum(axis=0)
                if depth:
                    miss = (miss @ layers[depth][0].T) * (active[depth] > 0)
                if decay:
                    slopes[0][:] += np.float32(decay) * layers[depth][0]
                for part, speed, slope in zip(layers[depth], speeds[depth], slopes, strict=True):
                    speed *= np.float32(0.9)
                    slope *= rate
                    speed -= slope
                    part += speed
        on_the_way = 100 * correct / len(x)
        # Going over all training pictures again takes time, so only when it may be done.
        last = step == MOST - 1
        trained = right(layers, x, y) if last or on_the_way > until - 1.5 else on_the_way
        history.append((step + 1, loss / len(x), trained, right(layers, *test)))
        if trained >= until:
            break
    return pd.DataFrame(history, columns=["pass", "loss", "train", "test"])
