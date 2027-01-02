# @name Learning on a client, and averaging
import numba as nb

SIZES = (784, 200, 200, 10)


def fresh(seed):
    """Two layers of 200 units, 199,210 numbers in all, in one array."""
    rng, parts = np.random.default_rng(seed), []
    for a, b in zip(SIZES[:-1], SIZES[1:], strict=True):
        reach = (6 / (a + b)) ** 0.5
        parts += [rng.uniform(-reach, reach, a * b), np.zeros(b)]
    return np.concatenate(parts).astype(np.float32)


@nb.njit(fastmath=True)
def layers(net):
    """Views of one array: for each layer its weights and its shifts."""
    a, b, c, d = SIZES
    one = a * b
    two = one + b + b * c
    three = two + c + c * d
    return (
        net[:one].reshape(a, b),
        net[one : one + b],
        net[one + b : two].reshape(b, c),
        net[two : two + c],
        net[two + c : three].reshape(c, d),
        net[three:],
    )


@nb.njit(fastmath=True)
def ahead(net, picture, h1, h2, out):
    """Most points of a digit are black, and a black point adds nothing."""
    w1, b1, w2, b2, w3, b3 = layers(net)
    h1[:] = b1
    for j in range(len(picture)):
        if picture[j] != 0:
            for k in range(len(h1)):
                h1[k] += picture[j] * w1[j, k]
    h2[:] = b2
    for j in range(len(h1)):
        h1[j] = max(h1[j], np.float32(0))
        if h1[j] != 0:
            for k in range(len(h2)):
                h2[k] += h1[j] * w2[j, k]
    out[:] = b3
    for j in range(len(h2)):
        h2[j] = max(h2[j], np.float32(0))
        for k in range(len(out)):
            out[k] += h2[j] * w3[j, k]
    top = out.max()
    total = np.float32(0)
    for k in range(len(out)):
        out[k] = np.exp(out[k] - top)
        total += out[k]
    out /= total


@nb.njit(fastmath=True)
def step(net, pictures, labels, some, size):
    """One step down the slope of the average loss over a batch."""
    w1, b1, w2, b2, w3, b3 = layers(net)
    many = len(some)
    h1, d1 = np.empty((many, SIZES[1]), np.float32), np.empty((many, SIZES[1]), np.float32)
    h2, d2 = np.empty((many, SIZES[2]), np.float32), np.empty((many, SIZES[2]), np.float32)
    d3 = np.empty((many, SIZES[3]), np.float32)
    for i in range(many):
        ahead(net, pictures[some[i]], h1[i], h2[i], d3[i])
        d3[i, labels[some[i]]] -= np.float32(1)
        for j in range(SIZES[2]):
            total = np.float32(0)
            if h2[i, j] > 0:
                for k in range(SIZES[3]):
                    total += w3[j, k] * d3[i, k]
            d2[i, j] = total
        for j in range(SIZES[1]):
            total = np.float32(0)
            if h1[i, j] > 0:
                for k in range(SIZES[2]):
                    total += w2[j, k] * d2[i, k]
            d1[i, j] = total
    move = np.float32(size / many)
    for i in range(many):
        picture = pictures[some[i]]
        for j in range(SIZES[0]):
            if picture[j] != 0:
                by = move * picture[j]
                for k in range(SIZES[1]):
                    w1[j, k] -= by * d1[i, k]
        for j in range(SIZES[1]):
            if h1[i, j] != 0:
                by = move * h1[i, j]
                for k in range(SIZES[2]):
                    w2[j, k] -= by * d2[i, k]
        for j in range(SIZES[2]):
            by = move * h2[i, j]
            for k in range(SIZES[3]):
                w3[j, k] -= by * d3[i, k]
        b1 -= move * d1[i]
        b2 -= move * d2[i]
        b3 -= move * d3[i]


@nb.njit(fastmath=True, parallel=True)
def at_clients(net, pictures, labels, orders, batch, size):
    """Each client begins from the same network and goes through its own digits, in the orders given
    (client, pass, digit). The average of what they end with."""
    many, passes, each = orders.shape
    ends = np.empty((many, len(net)), np.float32)
    for c in nb.prange(many):
        ends[c] = net
        for p in range(passes):
            for begin in range(0, each, batch):
                step(ends[c], pictures, labels, orders[c, p, begin : begin + batch], size)
    average = np.zeros(len(net), np.float32)
    for c in range(many):
        average += ends[c] / np.float32(many)
    return average


@nb.njit(fastmath=True, parallel=True)
def judged(net, pictures, labels):
    """The average loss, and the share read right."""
    many = len(pictures)
    lost, right = np.zeros(many), np.zeros(many)
    for i in nb.prange(many):
        h1, h2 = np.empty(SIZES[1], np.float32), np.empty(SIZES[2], np.float32)
        out = np.empty(SIZES[3], np.float32)
        ahead(net, pictures[i], h1, h2, out)
        lost[i] = -np.log(max(out[labels[i]], np.float32(1e-30)))
        right[i] = out.argmax() == labels[i]
    return lost.mean(), right.mean()


lost, right = judged(fresh(0), test_digits, test_names)
pd.DataFrame(
    {"numbers in the network": [len(fresh(0))], "loss": [lost], "right by chance": [right]}
)
