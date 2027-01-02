# @name A pendulum seen in pictures
SIDE, FRAMES, FILMS = 28, 100, 200


def drawn(angles):
    """A rod hanging from a point above the picture's edge, in gray, for many angles."""
    place = (np.arange(SIDE) + 0.5) / SIDE
    down, across = np.meshgrid(place, place - 0.5, indexing="ij")
    way = np.stack([np.cos(angles), np.sin(angles)], -1)[:, None, None]
    along = np.clip(down * way[..., 0] + across * way[..., 1], 0, 0.85)
    aside = np.hypot(down - along * way[..., 0], across - along * way[..., 1])
    return np.clip((0.08 - aside) * SIDE + 0.5, 0, 1).reshape(len(angles), -1).astype(np.float32)


def filmed(start):
    """Films of a swing of up to 30 degrees, one picture each twentieth of a second. States are the
    angle and a quarter of its speed, in which the energy is 1.875 (1 - cos) + momentum squared."""
    rng = np.random.default_rng(start)
    begin = np.stack([rng.uniform(-np.pi / 6, np.pi / 6, FILMS), rng.uniform(-1, 1, FILMS) / 4], -1)
    swing = lambda s: np.stack([4 * s[..., 1], -15 / 4 * np.sin(s[..., 0])], -1)
    states = follow(swing, begin, 0.05 * (FRAMES + 1), 10 * (FRAMES + 1), FRAMES + 2)
    pictures = drawn(states[..., 0].ravel()).reshape(FILMS, FRAMES + 2, -1)
    pairs = np.concatenate([pictures[:, :-1], pictures[:, 1:]], -1)
    return {"now": pairs[:, :-1], "next": pairs[:, 1:], "state": states[:, 1:-1]}


def energy_in_film(state):
    return 1.875 * (1 - np.cos(state[..., 0])) + state[..., 1] ** 2


films = [filmed(start) for start in range(3)]
pd.DataFrame(
    {"films": [FILMS], "pairs of pictures in each": [FRAMES], "numbers in a pair": [2 * SIDE**2]}
)
