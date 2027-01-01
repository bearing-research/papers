# @name Turn an 8 into a 3
FIFTH = 784 // 5


def named(credit):
    """The pixels that speak most for 8 and against 3, a fifth of the picture at most."""
    order = (-credit.reshape(*credit.shape[:2], -1)).argsort(axis=2)
    return (order.argsort(axis=2).reshape(credit.shape) < FIFTH) & (credit > 0)


def after_masking(credit):
    """Make those pixels black, and see how far the network's leaning moves."""
    left = np.where(named(credit), 0, eights).astype("f4")
    moves = [lean(net, eights) - lean(net, some) for net, some in zip(networks, left, strict=True)]
    return left, np.array(moves)


# By chance, as many pixels of each digit as Kernel SHAP names.
luck = np.random.default_rng(5).random((len(networks), *eights.shape)) * (eights > 0)
by_luck = (-luck.reshape(*luck.shape[:2], -1)).argsort(axis=2).argsort(axis=2).reshape(luck.shape)
luck *= by_luck < named(slow["Kernel SHAP"]).sum(axis=(2, 3, 4), keepdims=True)
slope = np.array(
    [jax.grad(lambda p, net=net: lean(net, p).sum())(jnp.array(eights)) for net in networks]
)
slope = slope * eights
credits = quick | slow | {"slope times pixel": slope, "pixels by chance": luck}
moved = pd.DataFrame({name: after_masking(c)[1].ravel() for name, c in credits.items()})
number = np.repeat([1, 2, 3], len(eights))
alike = {
    name: np.mean(
        [
            np.corrcoef(a[lit], b[lit])[0, 1]
            for sure, other in zip(slow["Kernel SHAP"], credit, strict=True)
            for a, b, lit in zip(sure, other, eights > 0, strict=True)
        ]
    )
    for name, credit in credits.items()
}
pd.DataFrame(
    [
        {
            "method": name,
            "pixels masked": named(credits[name]).sum(axis=(2, 3, 4)).mean(),
            "log-odds move by": moved[name].mean(),
            **{f"network {n}": by for n, by in moved[name].groupby(number).mean().items()},
            "correlation with Kernel SHAP": alike[name],
        }
        for name in credits
    ]
).round(3)
