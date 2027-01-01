# @name Eight layers that look at photos
# @timeout 7200
WIDE = (3, 16, 16, 32, 32, 32, 64, 64, 64)
PHOTO_LAYERS = tuple((3, 3, a, b) for a, b in zip(WIDE, WIDE[1:], strict=False)) + ((64, 10),)
LONG, SHORT = 20000, 4000
BENDS = {"ReLU": jax.nn.relu, "sigmoid": jax.nn.sigmoid}


def see(name, normed, rate, steps=LONG, seed=0):
    """Learn from photos as the paper does, 32 at a time, with a push from the last move and a
    rate that fades away. Gives how many photos held back, and new ones, it gets right."""
    bend = BENDS[name]
    net = start(seed, PHOTO_LAYERS, "fitted", normed)
    seen = []
    for _, now in learn(
        net, seed, photos, steps, rate, bend, batch=32, looks=40, push=0.9, fade=0.01
    ):
        seen.append(percent_right(now, photos, "choose", bend))
    return {
        "bend": name,
        "normalized": normed,
        "rate": rate,
        "steps": steps,
        "start": seed,
        "held back": np.array(seen),
        "right": percent_right(now, photos, "test", bend),
    }


PLAIN_RATES = (0.003, 0.01, 0.03, 0.1)
plain_sight = side_by_side(see, [("ReLU", False, rate) for rate in PLAIN_RATES])
plain_rate = max(plain_sight, key=lambda one: one["held back"][-1])["rate"]
shown = plain_sight + side_by_side(
    see,
    [("ReLU", True, times * plain_rate) for times in (1, 5, 30)]
    + [("ReLU", True, times * plain_rate, SHORT) for times in (1, 5, 30)]
    + [("sigmoid", False, rate) for rate in (0.01, 0.1, 1.0)]
    + [("sigmoid", True, times * plain_rate) for times in (5, 30)],
)
pd.DataFrame(
    [{k: v for k, v in one.items() if k not in ("held back", "start")} for one in shown]
).round(2)
