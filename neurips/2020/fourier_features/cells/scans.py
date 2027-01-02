# @name A head seen through from 20 sides
# @timeout 7200
# The pictures are made-up heads of ellipses, the Shepp-Logan phantom with each ellipse moved and
# changed a little by chance. What is shown is only how much lies along each of 64 lines, from each
# of 20 sides. The network still says what is at each place; its picture is added up along the
# lines and compared. The picture is 64 points a side here, 512 in the paper.
HEAD_SIDE, SIDES, SCAN_ROUNDS = 64, 20, 1000
HEADS_TO_CHOOSE, HEADS_TO_SCORE = range(1), range(1, 5)
SCAN_SPREADS = {"bell-shaped waves": (2, 3, 4, 6), "waves along the sides": (2, 3, 4, 5)}
# How dark, half as wide, half as high, middle across, middle up, turned by (degrees): Shepp and
# Logan's ten, with Toft's darkness.
ELLIPSES = np.array(
    [
        (1.0, 0.69, 0.92, 0, 0, 0),
        (-0.8, 0.6624, 0.874, 0, -0.0184, 0),
        (-0.2, 0.11, 0.31, 0.22, 0, -18),
        (-0.2, 0.16, 0.41, -0.22, 0, 18),
        (0.1, 0.21, 0.25, 0, 0.35, 0),
        (0.1, 0.046, 0.046, 0, 0.1, 0),
        (0.1, 0.046, 0.046, 0, -0.1, 0),
        (0.1, 0.046, 0.023, -0.08, -0.605, 0),
        (0.1, 0.023, 0.023, 0, -0.606, 0),
        (0.1, 0.023, 0.046, 0.06, -0.605, 0),
    ]
)


def head_of(seed, fine=4):
    """A head, each point the mean of 16 places in it. The skull (the first two) moves as one."""
    rng = np.random.default_rng(seed)
    points = (np.arange(HEAD_SIDE * fine) + 0.5) / (HEAD_SIDE * fine) * 2 - 1
    across, up = np.meshgrid(points, -points)
    page = np.zeros_like(across)
    moves = rng.normal(0, 1, ELLIPSES.shape) * (0.02, 0.01, 0.01, 0.02, 0.02, 5)
    moves[:2] = moves[0] * (0, 1, 1, 1, 1, 1)
    for dark, wide, high, x, y, turned in ELLIPSES + moves:
        c, s = np.cos(np.radians(turned)), np.sin(np.radians(turned))
        one, other = (across - x) * c + (up - y) * s, (up - y) * c - (across - x) * s
        page += dark * ((one / wide) ** 2 + (other / high) ** 2 <= 1)
    return np.clip(page, 0, 1).reshape(HEAD_SIDE, fine, HEAD_SIDE, fine).mean((1, 3))


def lines_through():
    """For each side and line, how much of each point of the picture lies on it."""
    matrix = np.zeros((SIDES * HEAD_SIDE, HEAD_SIDE + 2, HEAD_SIDE + 2), np.float32)
    steps = np.arange(HEAD_SIDE) - (HEAD_SIDE - 1) / 2
    for side in range(SIDES):
        c, s = np.cos(np.pi * side / SIDES), np.sin(np.pi * side / SIDES)
        aside, along = np.meshgrid(steps, steps, indexing="ij")
        down = np.clip(aside * s + along * c + (HEAD_SIDE + 1) / 2, 0, HEAD_SIDE + 0.999)
        right = np.clip(aside * c - along * s + (HEAD_SIDE + 1) / 2, 0, HEAD_SIDE + 0.999)
        line = side * HEAD_SIDE + np.arange(HEAD_SIDE)[:, None]
        i, j = down.astype(int), right.astype(int)
        for di, dj in ((0, 0), (0, 1), (1, 0), (1, 1)):
            part = np.abs(1 - di - (down - i)) * np.abs(1 - dj - (right - j))
            np.add.at(matrix, (line, i + di, j + dj), part / HEAD_SIDE)
    return matrix[:, 1:-1, 1:-1].reshape(len(matrix), -1)


heads = np.stack([head_of(seed) for seed in range(5)]).astype(np.float32)
through = jnp.asarray(lines_through())
head_places = jnp.float32(
    np.stack(np.meshgrid(np.arange(HEAD_SIDE), np.arange(HEAD_SIDE), indexing="ij"), 2) / HEAD_SIDE
).reshape(-1, 2)


def lines_loss(layers, told):
    seen, sums = told
    return ((through @ jax.nn.sigmoid(answer(layers, seen))[:, 0] - sums) ** 2).mean() / 2


def scanned(how, spread, pace, head):
    """The picture the network arrives at from the sums along the lines."""
    seen = seen_as(how, spread, head_places)
    layers = start(jax.random.key(0), (seen.shape[1], 256, 256, 256, 1), by_both)
    sums = through @ head.reshape(-1)
    layers = learn(lines_loss, layers, (seen, sums), pace, SCAN_ROUNDS)
    return np.asarray(jax.nn.sigmoid(answer(layers, seen))).reshape(HEAD_SIDE, HEAD_SIDE)


scan_settings = {
    "the place itself": PLAIN,
    "one wave a side": PLAIN,
    **{how: [(spread, 1e-3) for spread in spreads] for how, spreads in SCAN_SPREADS.items()},
}
rows, scans = [], {}
for how, settings in scan_settings.items():
    guesses = {
        one: np.mean([score_of(scanned(how, *one, heads[n]), heads[n]) for n in HEADS_TO_CHOOSE])
        for one in settings
    }
    chosen = max(guesses, key=guesses.get)
    for number in HEADS_TO_SCORE:
        said = scanned(how, *chosen, heads[number])
        rows.append((how, *chosen, number, score_of(said, heads[number])))
        if number == HEADS_TO_SCORE[0]:
            scans[how] = said
scan_runs = pd.DataFrame(rows, columns=["the network sees", "spread", "step size", "head", "score"])
scan_runs.groupby("the network sees", sort=False)[["spread", "step size", "score"]].mean()
