# @name A network that learns with some of its weights gone
SIZES = [784, 300, 100, 10]
OFTEN = 200  # Steps between two looks at the validation pictures.


def first_weights(seed):
    """Glorot's random start: the wider a layer, the smaller its weights. Offsets start at 0."""
    draw = np.random.default_rng(seed)
    return [
        draw.normal(0, (2 / (wide + high)) ** 0.5, (wide, high)).astype("f4")
        for wide, high in zip(SIZES, SIZES[1:], strict=False)
    ]


def outputs(weights, offsets, pictures):
    """What every layer gives for these pictures; the last is the scores of the ten answers."""
    active = [pictures]
    for depth, (weight, offset) in enumerate(zip(weights, offsets, strict=True)):
        given = active[-1] @ weight + offset
        if depth < len(weights) - 1:
            np.maximum(given, 0, out=given)
        active.append(given)
    return active


def judge(weights, offsets, pictures, answers):
    """The average loss, and how many answers in a hundred are right."""
    scores = outputs(weights, offsets, pictures)[-1]
    scores = scores - scores.max(axis=1, keepdims=True)
    right_score = scores[np.arange(len(answers)), answers]
    loss = np.log(np.exp(scores).sum(axis=1)) - right_score
    return float(loss.mean()), float((scores.argmax(axis=1) == answers).mean() * 100)


class Adam:
    """Adam for the numbers it is given, with the averages kept away from tiny numbers that
    processors are slow at."""

    def __init__(self, size, rate):
        self.rate, self.step = rate, 0
        self.mean, self.square, self.move = (np.zeros(size, "f4") for _ in range(3))

    def __call__(self, slope):
        self.step += 1
        slope += np.float32(1e-15)
        self.mean *= np.float32(0.9)
        np.multiply(slope, np.float32(0.1), out=self.move)
        self.mean += self.move
        self.square *= np.float32(0.999)
        slope *= slope
        slope *= np.float32(0.001)
        self.square += slope
        np.sqrt(self.square, out=self.move)
        self.move += np.float32(1e-8)
        np.divide(self.mean, self.move, out=self.move)
        self.move *= np.float32(self.rate * (1 - 0.999**self.step) ** 0.5 / (1 - 0.9**self.step))
        return self.move


def train(first, keep, pictures, steps, seed, rate=0.0012, batch=60):
    """Train from these first weights, with only the weights in *keep*, which a layer lists as
    places in its flattened table. Gives what was measured, and the last weights."""
    train_x, train_y = pictures["train"]
    check_x, check_y = pictures["check"]
    draw = np.random.default_rng(seed)
    weights = [np.zeros_like(w) for w in first]
    kept = [start.ravel()[places] for start, places in zip(first, keep, strict=True)]
    for weight, values, places in zip(weights, kept, keep, strict=True):
        weight.ravel()[places] = values
    offsets = [np.zeros(high, "f4") for high in SIZES[1:]]
    weight_rules = [Adam(len(places), rate) for places in keep]
    offset_rules = [Adam(len(offset), rate) for offset in offsets]
    history, best = [], None
    rows = np.arange(batch)
    order, at = draw.permutation(len(train_y)), 0
    for step in range(1, steps + 1):
        if at + batch > len(order):
            order, at = draw.permutation(len(train_y)), 0
        chosen = order[at : at + batch]
        at += batch
        active = outputs(weights, offsets, train_x[chosen])
        scores = active[-1]
        miss = np.exp(scores - scores.max(axis=1, keepdims=True))
        miss /= miss.sum(axis=1, keepdims=True)
        miss[rows, train_y[chosen]] -= 1
        miss /= np.float32(batch)
        for depth in (2, 1, 0):
            slope = (active[depth].T @ miss).ravel().take(keep[depth])
            offset_slope = miss.sum(axis=0)
            if depth:
                miss = (miss @ weights[depth].T) * (active[depth] > 0)
            kept[depth] -= weight_rules[depth](slope)
            weights[depth].ravel()[keep[depth]] = kept[depth]
            offsets[depth] -= offset_rules[depth](offset_slope)
        if step % OFTEN == 0:
            loss, right = judge(weights, offsets, check_x, check_y)
            history.append((loss, right))
            if best is None or loss < best[0]:
                best = (loss, step, [w.copy() for w in weights], [o.copy() for o in offsets])
    _, best_step, best_weights, best_offsets = best
    return {
        "best step": best_step,
        "test at best": judge(best_weights, best_offsets, *pictures["test"])[1],
        "test at end": judge(weights, offsets, *pictures["test"])[1],
        "train at end": judge(weights, offsets, train_x, train_y)[1],
        "check loss": [round(loss, 5) for loss, _ in history],
        "check right": [round(right, 2) for _, right in history],
    }, weights
