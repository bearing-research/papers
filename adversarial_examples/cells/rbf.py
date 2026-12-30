# @name A network that is only sure near what it knows
def distances(rbf, pictures):
    """How far a picture is from each digit's template, each pixel with its own weight. The network
    is exp(-distance) sure of that digit: certain at the template, and less the further away."""
    template, care = rbf
    away = pictures**2 @ care.T - 2 * pictures @ (care * template).T + (care * template**2).sum(1)
    return np.maximum(away, 1e-6)


def pull(rbf, pictures, back):
    """How each pixel changes the loss, from how the distances change it."""
    template, care = rbf
    return 2 * pictures * (back @ care) - 2 * back @ (care * template)


def rbf_miss(away, answers):
    """The loss asks for a sure yes from the right digit and a sure no from the nine others."""
    back = -1 / np.expm1(np.minimum(away, 80))
    back[np.arange(len(answers)), answers] = 1
    return back


def train_rbf(pictures, answers, seed, epochs=EPOCHS, rate=0.002):
    """Adam, from each digit's average picture as its template."""
    draw = np.random.default_rng(seed)
    sample = ink(pictures)
    template = np.stack([sample[answers == digit].mean(axis=0) for digit in range(10)])
    care = np.full((10, 784), 0.02, "f4")
    steps, done = epochs * (len(answers) // 100), 0
    mean = [np.zeros_like(care) for _ in range(2)]
    square = [np.zeros_like(care) for _ in range(2)]
    while done < steps:
        order = draw.permutation(len(answers))
        for at in range(0, len(order) - 99, 100):
            x, y = sample[order[at : at + 100]], answers[order[at : at + 100]]
            back = rbf_miss(distances((template, care), x), y) / 100
            back = np.clip(back, -1, 1).astype("f4")
            total, seen = back.sum(axis=0)[:, None], back.T @ x
            found = (
                2 * care * (template * total - seen),
                back.T @ x**2 - 2 * seen * template + total * template**2,
            )
            done += 1
            for i, (part, slope) in enumerate(zip((template, care), found, strict=True)):
                mean[i] += np.float32(0.1) * (slope - mean[i])
                square[i] += np.float32(0.001) * (slope**2 - square[i])
                size = rate * (1 - done / steps) * (1 - 0.999**done) ** 0.5
                part -= np.float32(size) * mean[i] / (np.sqrt(square[i]) + np.float32(1e-8))
            np.maximum(care, 0, out=care)
    return template, care


rbfs = side_by_side(train_rbf, [(*pictures["digits"]["train"], trial) for trial in range(5)])


def rbf_fast_sign(rbf, x, y, eps=EPS):
    return x + np.float32(eps) * np.sign(pull(rbf, x, rbf_miss(distances(rbf, x), y)))


def rbf_worst(rbf, x, y, eps=EPS):
    """The surest wrong answer within *eps*, exactly: move every pixel toward the template of the
    wrong digit that can be reached most closely. No other attack makes the network surer."""
    template, care = rbf
    left = np.stack(
        [
            np.maximum(np.abs(x - t) - np.float32(eps), 0) ** 2 @ c
            for t, c in zip(template, care, strict=True)
        ],
        axis=1,
    )
    left[np.arange(len(y)), y] = np.inf
    goal = template[left.argmin(axis=1)]
    return x + np.clip(goal - x, -np.float32(eps), np.float32(eps))


rows = []
for rbf in rbfs:
    clean = np.exp(-distances(rbf, test_x))
    error, sure = judge(np.exp(-distances(rbf, rbf_fast_sign(rbf, test_x, test_y))), test_y)
    worst_error, worst_sure = judge(np.exp(-distances(rbf, rbf_worst(rbf, test_x, test_y))), test_y)
    rows.append(
        {
            "wrong, %": judge(clean, test_y)[0],
            "sure of its answers, %": clean.max(axis=1).mean() * 100,
            "wrong when attacked, %": error,
            "sure of the wrong answer, %": sure,
            "wrong at the surest wrong answer, %": worst_error,
            "sure there, %": worst_sure,
        }
    )
rbf_table = pd.DataFrame(rows).mean()
rbf_table.round(2).to_frame("average of five RBF networks").rename_axis("measure").reset_index()
