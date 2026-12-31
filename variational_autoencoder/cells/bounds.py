# @name Five sizes, two ways to learn
# @timeout 7200
MILLIONS = 10
WAYS = {"the paper's way": by_bound, "wake and sleep": by_wake_and_sleep}
SIZES = (0.01, 0.02, 0.1)  # the paper's three step sizes for Adagrad


def best_size(loss, x, latent, **settings):
    """As in the paper, the step size that does best early on, on the digits learned from."""
    early = {size: learn(loss, x, x, latent, 0.1, size, looks=1, **settings)[1] for size in SIZES}
    return max(SIZES, key=lambda size: early[size]["learned from"].iloc[-1])


def one_model(latent, way):
    size = best_size(WAYS[way], learn_x, latent)
    on_the_way, path = learn(WAYS[way], learn_x, new_x, latent, MILLIONS, size)
    return on_the_way[-1], path.assign(latent=latent, way=way, size=size)


asked = [(latent, way) for latent in (200, 20, 10, 5, 3) for way in WAYS]
learned = side_by_side(one_model, *zip(*asked, strict=True))
models = {what: weights for what, (weights, _) in zip(asked, learned, strict=True)}
bounds = pd.concat([path for _, path in learned], ignore_index=True)
last = bounds[np.isclose(bounds["millions"], MILLIONS)]
last = last[["latent", "way", "size", "learned from", "new"]].sort_values(["latent", "way"])
last.reset_index(drop=True).round({"learned from": 1, "new": 1})
