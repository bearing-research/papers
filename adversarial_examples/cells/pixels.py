# @name The same digits in fewer pixels
# @timeout 1800
GRID = np.geomspace(0.001, 0.8, 500)  # Each size is 1.3% more than the last.


def coarser(x, side):
    """Average the pixels in blocks, to *side* by *side*."""
    block = 28 // side
    return x.reshape(-1, side, block, side, block).mean(axis=(2, 4)).reshape(-1, side * side)


def smallest_that_fools(network, x, y):
    """For each digit the network has right, the smallest attack that makes it wrong."""
    right = scores(network, x)[0].argmax(axis=1) == y
    x, y = x[right], y[right]
    way = fast_sign(network, x, y, 1) - x
    needed = np.full(len(y), np.inf)
    for eps in GRID[::-1]:
        wrong = scores(network, x + np.float32(eps) * way)[0].argmax(axis=1) != y
        needed[wrong] = eps
    return needed


def at_side(name, side, trial, parts, network):
    (x, y), (seen_x, seen_y) = parts["train"], parts["test"]
    if network is None:
        network = train([] if name == "softmax" else MAXOUT, coarser(x, side), y, trial)
    x, y = ink(coarser(seen_x[:2000], side)), seen_y[:2000]
    return {
        "model": name,
        "pixels": side * side,
        "wrong, %": fooled(network, x, y)[0],
        "middle smallest eps": float(np.median(smallest_that_fools(network, x, y))),
        "wrong when attacked, %": fooled(network, fast_sign(network, x, y), y)[0],
    }


# At 28 by 28 these are networks trained above.
jobs = [
    (name, side, trial, pictures["digits"], whole if side == 28 else None)
    for name, trained_before in (
        ("softmax", networks["softmax"]),
        ("maxout", networks["dropout alone"][:3]),
    )
    for side in (7, 14, 28)
    for trial, whole in enumerate(trained_before)
]
by_pixels = average(side_by_side(at_side, jobs), ["model", "pixels"])
by_pixels.round(4).reset_index()
