# @name A thousand tests for each
# @timeout 3600
ASKED = 15


def points_of(name, rows):
    """Where a network puts every drawing of these characters, turned each of four ways."""
    net, known = taught[name]
    place = jax.jit(lambda x: places(net, x, known)[0])
    ways = []
    for quarter in range(4):
        some = np.rot90(characters[rows], quarter, axes=(-2, -1)).reshape(-1, 28, 28)
        ways.append(np.concatenate([place(some[n : n + 1000]) for n in range(0, len(some), 1000)]))
    return np.concatenate(ways).reshape(4 * len(rows), 20, -1)


def test(name, kinds, shown, games=1000):
    """The share of drawings named right in each of a thousand games. All networks that are tested
    on the same characters get the same games."""
    points, lesson = put[name], LESSONS[name][0]
    name_them = jax.jit(lambda a, b: scores_for(a, b, lesson).argmax(axis=1))
    draw = np.random.default_rng([kinds, shown])
    right = np.empty(games)
    which = np.repeat(np.arange(kinds), ASKED)
    for game in range(games):
        chosen = draw.choice(len(points), kinds, replace=False)
        people = draw.random((kinds, 20)).argsort(axis=1)[:, : shown + ASKED]
        some = points[chosen[:, None], people]
        asked = some[:, shown:].reshape(len(which), -1)
        right[game] = 100 * (np.asarray(name_them(some[:, :shown], asked)) == which).mean()
    return right


GAMES = ((5, 1), (5, 5), (20, 1), (20, 5))
STRANGE = ("no strange alphabet", "other characters of theirs too")
put = {n: points_of(n, strange_test if n in STRANGE else kept_back) for n in LESSONS}
jobs = [(name, kinds, shown) for name in LESSONS for kinds, shown in GAMES]
with ThreadPoolExecutor(4) as pool:
    results = list(pool.map(lambda job: test(*job), jobs))
games = dict(zip(jobs, results, strict=True))
table = pd.DataFrame(
    [
        {"network": name}
        | {
            f"{kinds} kinds, {shown} shown": games[name, kinds, shown].mean()
            for kinds, shown in GAMES
        }
        for name in LESSONS
    ]
)
table.round(2)
