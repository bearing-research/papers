# @name A network, and which of its weights matter
from itertools import pairwise


def view(pictures, order):
    """These pictures as the network sees them, with the task's pixels in their order."""
    return pictures[:, order].astype("f4") / np.float32(255)


def outputs(layers, pictures, drop=None):
    """What every layer gives for these pictures; the last is the scores of the ten digits."""
    active = [pictures]
    if drop is not None:
        active = [pictures * (drop.random(pictures.shape, dtype="f4") > 0.2) / np.float32(0.8)]
    for depth, (weights, offsets) in enumerate(layers):
        given = active[-1] @ weights + offsets
        if depth < len(layers) - 1:
            np.maximum(given, 0, out=given)
            if drop is not None:
                given *= (drop.random(given.shape, dtype="f4") > 0.5) * np.float32(2)
        active.append(given)
    return active


def chances(scores):
    powers = np.exp(scores - scores.max(axis=1, keepdims=True))
    return powers / powers.sum(axis=1, keepdims=True)


def cut(values, sizes):
    """One long list of numbers, seen as the weights and offsets of each layer."""
    layers, start = [], 0
    for wide, high in pairwise(sizes):
        middle, end = start + wide * high, start + wide * high + high
        layers.append((values[start:middle].reshape(wide, high), values[middle:end]))
        start = end
    return layers


def backward(layers, active, miss, slopes):
    """The slope of the loss for each weight, from how far the last layer's answers miss."""
    for depth in range(len(layers) - 1, -1, -1):
        np.matmul(active[depth].T, miss, out=slopes[depth][0])
        miss.sum(axis=0, out=slopes[depth][1])
        if depth:
            miss = (miss @ layers[depth][0].T) * (active[depth] > 0)


def importance(layers, pictures, sizes):
    """The diagonal of the Fisher information: how much each weight moves the answers.

    It is the square of each picture's own slope, averaged over the pictures and over the ten
    answers the network could give, each as often as the network gives it.
    """
    active = outputs(layers, pictures)
    said = chances(active[-1])
    fisher = np.zeros(sum(w.size + o.size for w, o in layers), "f4")
    parts = cut(fisher, sizes)
    for digit in range(said.shape[1]):
        miss = said.copy()
        miss[:, digit] -= 1
        for depth in range(len(layers) - 1, -1, -1):
            squares = said[:, [digit]] * miss**2
            parts[depth][0][:] += (active[depth] ** 2).T @ squares
            parts[depth][1][:] += squares.sum(axis=0)
            if depth:
                miss = (miss @ layers[depth][0].T) * (active[depth] > 0)
    return fisher / len(pictures)
