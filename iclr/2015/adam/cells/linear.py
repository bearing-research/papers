# @name Logistic regression, every method at every step size
# @timeout 3600
SIZES = np.array([10 ** (n / 2) for n in range(-7, 3)])  # 0.0003, 0.001, 0.003, ... 10


def fit_linear(train, test, method, passes, drop=0.0, sizes=SIZES, l2=1e-4, seed=0):
    """Logistic regression once for each step size, side by side, on the same batches of 128:
    with steps that shrink, step t divided by the root of t as in the paper, and without."""
    (x, y), (x_new, y_new) = train, test
    rule, settings = METHODS[method]
    rng = np.random.default_rng(seed)
    kinds, runs = y.max() + 1, 2 * len(sizes)
    shrinks = np.repeat([True, False], len(sizes))
    w = np.zeros((x.shape[1], runs * kinds), np.float32)
    b = np.zeros((1, runs * kinds), np.float32)
    memory, t, costs = {"w": {}, "b": {}}, 0, []
    for _ in range(passes):
        order = rng.permutation(len(y))
        cost = np.zeros(runs)
        for at in range(0, len(y), 128):
            some = order[at : at + 128]
            seen, right = x[some], y[some]
            if drop:
                kept = rng.random(seen.nnz, np.float32) >= drop
                seen.data = seen.data * kept / np.float32(1 - drop)
            p = chances((seen @ w + b).reshape(len(some), runs, kinds))
            rows = np.arange(len(some))
            cost -= np.log(p[rows, :, right] + 1e-30).sum(axis=0)
            p[rows, :, right] -= 1
            off = p.reshape(len(some), -1) / np.float32(len(some))
            t += 1
            size = np.tile(sizes, 2) / np.where(shrinks, np.sqrt(t), 1)
            size = np.repeat(size, kinds).astype(np.float32)
            rule(w, seen.T @ off + np.float32(l2) * w, memory["w"], size, t, **settings)
            rule(b, off.sum(axis=0, keepdims=True), memory["b"], size, t, **settings)
        costs.append(cost / len(y))
    answers = (x_new @ w + b).reshape(len(y_new), runs, kinds).argmax(axis=2)
    wrong = 100 * (answers != y_new[:, None]).mean(axis=0)
    return pd.DataFrame(
        {
            "method": method,
            "shrinking steps": np.repeat(shrinks, passes),
            "size": np.repeat(np.tile(sizes, 2), passes),
            "pass": np.tile(np.arange(1, passes + 1), runs),
            "cost": np.array(costs).T.ravel(),
            "wrong on new, %": np.repeat(wrong, passes),
        }
    )


TASKS = {"digits": (*digits, 45, 0.0), "reviews": (*reviews, 60, 0.5)}
LINEAR = [m for m in METHODS if m != "AdaDelta"]
jobs = [(task, method) for task in TASKS for method in LINEAR]


def do(job):
    out = fit_linear(*TASKS[job[0]][:2], job[1], *TASKS[job[0]][2:])
    out.insert(0, "task", job[0])
    return out


linear = pd.concat(side_by_side(do, jobs), ignore_index=True)
linear
