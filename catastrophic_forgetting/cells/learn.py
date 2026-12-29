# @name Learn one task after another
from itertools import pairwise

BATCH = 128
PASSES = 4  # over the pictures of each task
SIZES = (784, 400, 400, 10)  # pixels, two layers, and the ten digits


def score(layers, task):
    """The share of the task's test pictures the network gets right, in %."""
    said = outputs(layers, view(task["test"][0], task["order"]))[-1].argmax(axis=1)
    return 100 * np.mean(said == task["test"][1])


def learn(tasks, rate, *, keep=None, strength=0, epochs=PASSES, sizes=SIZES, looks=0, seed=0):
    """Train one network on each task in turn, and test it on every task so far.

    It is tested after each task, or `looks` times in every pass over the pictures.

    keep is what guards the old tasks: None, "dropout", "equal" (L2: a spring on every
    weight), "important" (EWC: springs as stiff as each weight matters), or a number of
    pictures of each old task to store and mix in.
    """
    if (keep in ("equal", "important")) != (strength > 0):
        raise ValueError("springs need a strength above 0, and nothing else takes one")
    if not (isinstance(keep, int) or keep in (None, "dropout", "equal", "important")):
        raise ValueError(f"no such way to guard the old tasks: {keep!r}")
    rng = np.random.default_rng(seed)
    values = np.concatenate(
        [
            part
            for wide, high in pairwise(sizes)
            for part in (rng.normal(0, np.sqrt(2 / wide), wide * high), np.zeros(high))
        ]
    ).astype("f4")
    slope = np.zeros_like(values)
    layers, slopes = cut(values, sizes), cut(slope, sizes)
    # The springs of all old tasks add up to one: how stiff, and stiffness times where it rests.
    stiff, rest = np.zeros_like(values), np.zeros_like(values)
    stored, history = [], []

    for number, task in enumerate(tasks):
        pictures, labels = task["train"]
        pull = np.float32(rate * strength) * rest
        hold = 1 / (1 + np.float32(rate * strength) * stiff)
        for epoch in range(epochs):
            count = max(1, len(pictures) // BATCH)
            batches = np.array_split(rng.permutation(len(pictures)), count)
            for step, rows in enumerate(batches, start=1):
                x, y = view(pictures[rows], task["order"]), labels[rows]
                if stored:
                    # As many stored pictures as new ones, drawn from all the old tasks.
                    draw = rng.integers(len(stored[0]), size=len(rows))
                    x, y = np.concatenate([x, stored[0][draw]]), np.append(y, stored[1][draw])
                active = outputs(layers, x, rng if keep == "dropout" else None)
                miss = chances(active[-1])
                miss[np.arange(len(y)), y] -= 1
                backward(layers, active, miss / len(y), slopes)
                values -= np.float32(rate) * slope
                if strength and number:
                    values += pull
                    values *= hold
                if looks:
                    test_now = step % max(1, count // looks) == 0
                else:
                    test_now = epoch == epochs - 1 and step == len(batches)
                if test_now:
                    history += [
                        (number + 1, number * epochs + epoch + step / len(batches), old + 1, s)
                        for old, s in enumerate(score(layers, t) for t in tasks[: number + 1])
                    ]
        wanted = max(2000, keep) if isinstance(keep, int) else 2000
        some = rng.choice(len(pictures), min(wanted, len(pictures)), replace=False)
        if keep == "equal":
            weight = np.ones_like(values)
        elif keep == "important":
            weight = importance(layers, view(pictures[some], task["order"]), sizes)
        else:
            weight = 0
        stiff += weight
        rest += weight * values
        if isinstance(keep, int):
            new = view(pictures[some[:keep]], task["order"]), labels[some[:keep]]
            stored = [np.concatenate(p) for p in zip(stored, new, strict=True)] if stored else new
    return pd.DataFrame(history, columns=["learned", "epoch", "task", "right"]), layers
