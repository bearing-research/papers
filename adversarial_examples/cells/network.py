# @name A maxout network, and how its loss changes with the picture
import numpy as np

PIECES = 5  # A maxout unit gives the largest of five weighted sums.


def new_network(units, seed, inputs=784):
    """Weights and offsets, layer by layer. The last layer gives a score for each of ten answers;
    with no units before it, this is the paper's softmax classifier."""
    draw = np.random.default_rng(seed)
    wide = [inputs, *units]
    high = [size * PIECES for size in units] + [10]
    spread = 0.005 if units else 0.0
    return [
        [draw.uniform(-spread, spread, (w, h)).astype("f4"), np.zeros(h, "f4")]
        for w, h in zip(wide, high, strict=True)
    ]


def scores(network, pictures, draw=None):
    """The ten scores of each picture, and what each layer saw on the way. With *draw*, dropout
    leaves out a fifth of the pixels and half of the units, and scales up the rest."""
    seen, value = [], pictures
    for depth, (weight, offset) in enumerate(network):
        if draw is not None and len(network) > 1:
            stay = 0.5 if depth else 0.8
            mask = (draw.random(value.shape, "f4") < stay) * np.float32(1 / stay)
            value = value * mask
        else:
            mask = None
        total = value @ weight + offset
        winner = None
        if depth < len(network) - 1:
            pieces = total.reshape(len(total), -1, PIECES)
            winner = pieces.argmax(axis=2)[:, :, None]
            total = np.take_along_axis(pieces, winner, 2)[:, :, 0]
        seen.append((value, mask, winner))
        value = total
    return value, seen


def slopes(network, seen, back, to_pixels=True):
    """Backpropagation: from how the loss changes with the scores to how it changes with each
    weight, each offset and, last, if wanted, each pixel, the ones dropout left out as well."""
    found = []
    for (weight, _), (value, mask, winner) in zip(network[::-1], seen[::-1], strict=True):
        if winner is not None:
            wide = np.zeros((*back.shape, PIECES), "f4")
            np.put_along_axis(wide, winner, back[:, :, None], 2)
            back = wide.reshape(len(back), -1)
        found.append((value.T @ back, back.sum(axis=0)))
        if len(found) == len(network):
            return found[::-1], back @ weight.T if to_pixels else None
        back = back @ weight.T
        if mask is not None:
            back *= mask


def chances(score):
    """Softmax: scores as probabilities that sum to 1."""
    raised = np.exp(score - score.max(axis=1, keepdims=True))
    return raised / raised.sum(axis=1, keepdims=True)


def miss(score, answers):
    """How the loss, minus the log of the right answer's probability, changes with each score. For
    the right answer that is its probability less 1, but a probability near 1 is rounded to 1. The
    others' sum says the same and is not lost."""
    back, rows = chances(score), np.arange(len(answers))
    back[rows, answers] = 0
    back[rows, answers] = -back.sum(axis=1)
    return back
