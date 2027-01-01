# @name What the tolerance buys
# @timeout 3600
from time import perf_counter

TOLERANCES = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5)
some_digits, their_names = (part[:128] for part in digits["test"])


@jax.jit
def there_and_back(net, x, tolerance):
    """The end of the flow, the looks it took, and those of the way back, for what the loss gains
    from each number of the end."""
    weights = (net["blocks"][0],)
    end, looks = solve(flowing, halves(net, x), 0.0, 1.0, tolerance, *weights)

    def loss(end):
        return -jax.nn.log_softmax(read_off(net, end))[jnp.arange(len(x)), their_names].mean()

    _, _, back = backward(flowing, end, jax.grad(loss)(end), 0.0, 1.0, tolerance, weights)
    return end, looks, back


only_there = jax.jit(
    lambda net, x, tolerance: solve(flowing, halves(net, x), 0.0, 1.0, tolerance, net["blocks"][0])[
        0
    ]
)
nearly_exact = jax.jit(
    lambda net, x: even_steps(flowing, halves(net, x), 0.0, 1.0, 100, net["blocks"][0])
)


def seconds_for(net, tolerance):
    """The shortest of nine times, which other work on the machine disturbs least."""
    spent = []
    for _ in range(9):
        began = perf_counter()
        only_there(net, some_digits, tolerance).block_until_ready()
        spent.append(perf_counter() - began)
    return min(spent)


rows = []
for seed in range(3):
    net = readers["flow", seed][0]
    exact = nearly_exact(net, some_digits)
    only_there(net, some_digits, 1e-1)
    for tolerance in TOLERANCES:
        end, looks, back = there_and_back(net, some_digits, tolerance)
        rows.append(
            {
                "start": seed,
                "tolerance": tolerance,
                "off by": float(jnp.sqrt(((end - exact) ** 2).mean() / (exact**2).mean())),
                "looks there": int(looks),
                "looks back": int(back),
                "ms": 1000 * seconds_for(net, tolerance),
                "wrong, %": percent_wrong(net, "flow", tolerance),
            }
        )
by_tolerance = pd.DataFrame(rows)
by_tolerance.groupby("tolerance", sort=False).mean().drop(columns="start").reset_index()
