# @name Kernel SHAP and LIME on twenty eights
# @timeout 7200
ASKED = 50000


def credit_of(method, net, picture, draw):
    """Each pixel that is not black is a feature, and one that is not known is black."""
    lit = np.flatnonzero(picture.ravel())

    def game(sets):
        worth = []
        for start in range(0, len(sets), 2000):
            some = np.zeros((2000, 784), "f4")
            part = sets[start : start + 2000]
            some[: len(part), lit] = part * picture.ravel()[lit]
            worth.append(np.asarray(lean(net, some.reshape(-1, 28, 28, 1)))[: len(part)])
        return np.concatenate(worth).astype(float)

    credit = np.zeros(784)
    credit[lit] = method(game, len(lit), ASKED, draw)
    return credit.reshape(28, 28, 1)


slow, seconds = {}, {}
for name, method in (("Kernel SHAP", kernel_shap), ("LIME", lime)):
    began = perf_counter()
    slow[name] = np.array(
        [
            [credit_of(method, net, one, np.random.default_rng(n)) for n, one in enumerate(eights)]
            for net in networks
        ]
    )
    seconds[name] = (perf_counter() - began) / len(eights) / len(networks)
for name, nearer in (("first DeepLIFT", False), ("new DeepLIFT", True)):
    jax.block_until_ready(deeplift(networks[0], eights[:1], GOAL, nearer))  # The first compiles it.
    began = perf_counter()
    for _ in range(20):
        jax.block_until_ready(deeplift(networks[0], eights[:1], GOAL, nearer))
    seconds[name] = (perf_counter() - began) / 20
pd.DataFrame([{"method": name, "seconds a picture": s} for name, s in seconds.items()]).round(4)
