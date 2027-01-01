# @name Turn an 8 into a 3
FIFTH = 784 // 5


def after_masking(credit):
    """Make black the pixels that speak most for 8 and against 3, a fifth of the picture at most,
    and see how far the network's leaning moves."""
    order = (-credit.reshape(*credit.shape[:2], -1)).argsort(axis=2)
    rank = order.argsort(axis=2).reshape(credit.shape)
    left = np.where((rank < FIFTH) & (credit > 0), 0, eights).astype("f4")
    moves = [lean(net, eights) - lean(net, some) for net, some in zip(networks, left, strict=True)]
    return left, np.array(moves)


luck = np.random.default_rng(5).random((len(networks), *eights.shape)) * (eights > 0)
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
            "log-odds move by": moved[name].mean(),
            **{f"network {n}": by for n, by in moved[name].groupby(number).mean().items()},
            "correlation with Kernel SHAP": alike[name],
        }
        for name in credits
    ]
).round(3)
