# @name How many latent variables are put to use?
def used(weights, x, least=0.01):
    """A latent variable whose guess hardly leaves the standard normal says nothing about the
    picture. This counts the others, and the nats they hold per picture."""
    mean, spread = encode(weights, jnp.asarray(x))
    each = 0.5 * (jnp.exp(spread) + mean**2 - 1 - spread).mean(axis=0)
    return {"in use": int((each > least).sum()), "nats held": round(float(each.sum()), 1)}


pd.DataFrame(
    [
        {"latent": latent} | used(weights, new_x)
        for (latent, way), weights in sorted(models.items())
        if way == "the paper's way"
    ]
)
