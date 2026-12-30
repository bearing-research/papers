# @name Adam without its correction, on an autoencoder
# @timeout 3600
def soft(z):
    return np.maximum(z, 0) + np.log1p(np.exp(-np.abs(z)))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def start_autoencoder(rng, seen=784, hidden=500, inner=50):
    layers = []
    for a, b in ((seen, hidden), (hidden, 2 * inner), (inner, hidden), (hidden, seen)):
        layers += [rng.standard_normal((a, b), np.float32) / np.sqrt(a), np.zeros(b, np.float32)]
    layers[2] *= 0.1
    return [w.astype(np.float32) for w in layers]


def bound_and_slopes(layers, x, rng):
    """The paper's variational autoencoder: the cost, summed, and the gradient of its mean."""
    w1, b1, w2, b2, w3, b3, w4, b4 = layers
    into = x @ w1 + b1
    h = soft(into)
    mean, log_var = np.split(h @ w2 + b2, 2, axis=1)
    noise = rng.standard_normal(mean.shape, np.float32) * np.exp(log_var / 2)
    z = mean + noise
    out = z @ w3 + b3
    k = soft(out)
    y = k @ w4 + b4
    cost = (soft(y) - x * y).sum() + 0.5 * (mean**2 + np.exp(log_var) - 1 - log_var).sum()
    n = np.float32(len(x))
    dy = (sigmoid(y) - x) / n
    dk = (dy @ w4.T) * sigmoid(out)
    dz = dk @ w3.T
    dq = np.hstack([dz + mean / n, dz * noise / 2 + (np.exp(log_var) - 1) / (2 * n)])
    dh = (dq @ w2.T) * sigmoid(into)
    slopes = []
    for seen, off in ((x, dh), (h, dq), (z, dk), (k, dy)):
        slopes += [seen.T @ off, off.sum(axis=0)]
    return cost, slopes


def train_autoencoder(size, beta1, beta2, correct, pictures=10_000, passes=10, seed=0):
    """The cost of a picture over the last pass, or infinity if training blew up."""
    x, rng = digits[0][0][:pictures], np.random.default_rng(seed)
    layers, memory, t = start_autoencoder(rng), {}, 0
    for _ in range(passes):
        order, total = rng.permutation(len(x)), 0.0
        for at in range(0, len(x), 100):
            cost, slopes = bound_and_slopes(layers, x[order[at : at + 100]], rng)
            total += cost
            t += 1
            step_all(
                adam, layers, slopes, memory, size, t, beta1=beta1, beta2=beta2, correct=correct
            )
        if not total / len(x) < 1e4:
            return np.inf
    return total / len(x)


STEPS = [10 ** (n / 2) for n in range(-8, -3)]  # 0.0001, 0.0003, 0.001, 0.003, 0.01
jobs = [
    {"beta1": beta1, "beta2": beta2, "size": size, "correct": correct}
    for beta1 in (0.0, 0.9)
    for beta2 in (0.99, 0.999, 0.9999)
    for size in STEPS
    for correct in (True, False)
]
costs = side_by_side(lambda job: train_autoencoder(**job), jobs)
correction = pd.DataFrame(jobs).assign(cost=costs)
correction["correct"] = correction["correct"].map({True: "corrected", False: "not corrected"})
shown = correction.pivot(index=["beta1", "beta2", "correct"], columns="size", values="cost")
shown.round(1).rename(columns=lambda size: f"step {size:.1g}").reset_index()
