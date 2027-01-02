# @name What the way back keeps in memory
def pull_of(how):
    """The slopes of a sum of the end, for all weights of the flow."""

    def total(weights, x, tolerance):
        if how == "adjoint":
            end = flow(flowing, x, 0.0, 1.0, tolerance, (weights,))
        else:
            end = even_steps(flowing, x, 0.0, 1.0, how, weights)
        return end.sum()

    return jax.jit(jax.grad(total))


def megabytes(how, tolerance=1e-3):
    """What the compiled way there and back needs beside what goes in and comes out."""
    weights = readers["flow", 0][0]["blocks"][0]
    x = jnp.zeros((128, 7, 7, WIDE))
    return (
        pull_of(how).lower(weights, x, tolerance).compile().memory_analysis().temp_size_in_bytes
        / 1e6
    )


kept = pd.DataFrame(
    [
        {
            "way back": "adjoint",
            "looks there": by_tolerance.groupby("tolerance")["looks there"].mean()[tolerance],
            "MB": megabytes("adjoint", tolerance),
        }
        for tolerance in TOLERANCES
    ]
    + [
        {"way back": "through the steps", "looks there": 4 * n, "MB": megabytes(n)}
        for n in (2, 4, 8, 16, 32)
    ]
)
kept.round(1)
