# @name A network with dropout
# @timeout 3600
def start_network(rng, widths=(784, 1000, 1000, 10)):
    """Weights and offsets of each layer. The last layer starts small."""
    layers = []
    for n, (a, b) in enumerate(zip(widths[:-1], widths[1:], strict=True)):
        spread = np.sqrt(2 / a) * (0.1 if n == len(widths) - 2 else 1)
        layers += [spread * rng.standard_normal((a, b), np.float32), np.zeros(b, np.float32)]
    return [w.astype(np.float32) for w in layers]


def answer(layers, x):
    for w, b in zip(layers[:-2:2], layers[1:-2:2], strict=True):
        x = np.maximum(x @ w + b, 0)
    return (x @ layers[-2] + layers[-1]).argmax(axis=1)


def cost_and_slopes(layers, x, y, rng, drop=0.5):
    """The cost of some pictures, summed, and the gradient of its mean for every array. Half
    of the numbers inside the network are left out at random."""
    seen = [x]
    for w, b in zip(layers[:-2:2], layers[1:-2:2], strict=True):
        x = np.maximum(x @ w + b, 0)
        x *= rng.random(x.shape, np.float32) >= drop
        x /= np.float32(1 - drop)
        seen.append(x)
    p, rows = chances(x @ layers[-2] + layers[-1]), np.arange(len(y))
    cost = -np.log(p[rows, y] + 1e-30).sum()
    p[rows, y] -= 1
    off, slopes = p / np.float32(len(y)), []
    for n in range(len(seen) - 1, -1, -1):
        slopes = [seen[n].T @ off, off.sum(axis=0)] + slopes
        if n:
            off = (off @ layers[2 * n].T) * (seen[n] > 0) / np.float32(1 - drop)
    return cost, slopes


def train_network(method, size, passes, state=None, seed=0):
    """Train, or train on from `state`. Returns a row for each pass, and the state."""
    (x, y), (x_new, y_new) = digits
    rule, settings = METHODS[method]
    if state is None:
        rng = np.random.default_rng(seed)
        state = {"rng": rng, "layers": start_network(rng), "memory": {}, "t": 0, "log": []}
    layers, rng = state["layers"], state["rng"]
    for _ in range(passes):
        order, total = rng.permutation(len(y)), 0.0
        for at in range(0, len(y), 128):
            some = order[at : at + 128]
            cost, slopes = cost_and_slopes(layers, x[some], y[some], rng)
            total += cost
            state["t"] += 1
            step_all(rule, layers, slopes, state["memory"], size, state["t"], **settings)
        wrong = 100 * (answer(layers, x_new) != y_new).mean()
        state["log"].append(
            {
                "method": method,
                "size": size,
                "pass": len(state["log"]) + 1,
                "cost": total / len(y),
                "wrong on new, %": wrong,
            }
        )
        if not total / len(y) < 5:
            break  # it has blown up, or is about to
    return state


# Four sizes each, for a few passes. The best two then go on to the end.
TRIES = {
    "AdaGrad": (0.003, 0.01, 0.03, 0.1),
    "RMSProp": (0.0001, 0.0003, 0.001, 0.003),
    "AdaDelta": (0.3, 1, 3, 10),
    "SGD, momentum 0.9": (0.01, 0.03, 0.1, 0.3),
    "Adam": (0.0001, 0.0003, 0.001, 0.003),
}
SHORT, LONG = 3, 50
jobs = [(method, size) for method, sizes in TRIES.items() for size in sizes]


def last_cost(state):
    return state["log"][-1]["cost"] if len(state["log"]) >= SHORT else np.inf


tried = dict(zip(jobs, side_by_side(lambda job: train_network(*job, SHORT), jobs), strict=True))
best_two = []
for method in TRIES:
    own = [job for job in jobs if job[0] == method]
    best_two += sorted(own, key=lambda job: last_cost(tried[job]))[:2]
side_by_side(lambda job: train_network(*job, LONG - SHORT, tried[job]), best_two)
network = pd.DataFrame([row for job in jobs for row in tried[job]["log"]])
network
