# @name All of them, attacked
# @timeout 1800
def small_steps(network, x, y, eps=EPS, steps=40):
    """A stronger attack that stays as close: start at random within *eps*, take many small steps
    that raise the loss, and never leave the box (Madry and others)."""
    eps = np.float32(eps)
    draw = np.random.default_rng(0)
    at = x + eps * (2 * draw.random(x.shape, "f4") - 1)
    for _ in range(steps):
        at = np.clip(fast_sign(network, at, y, 2.5 * eps / steps), x - eps, x + eps)
    return at


def tested(kind, epochs, network, stranger, x, y, eps):
    """*stranger* is a network trained without attacks, whose examples are tried on this one."""
    own, sure = fooled(network, fast_sign(network, x, y, eps), y)
    return {
        "network": kind,
        "rounds": epochs,
        "wrong, %": fooled(network, x, y)[0],
        "attacked, %": own,
        "sure of the wrong answer, %": sure,
        "attacked through another, %": fooled(network, fast_sign(stranger, x, y, eps), y)[0],
        "attacked in 40 steps, %": fooled(
            network, small_steps(network, x[:2000], y[:2000], eps), y[:2000]
        )[0],
    }


runs = pd.DataFrame(
    side_by_side(
        tested,
        [
            (kind, LONG, network, maxouts[(trial + 1) % 5], test_x, test_y, EPS)
            for (kind, trial), network in zip(long_jobs, maxouts + defended, strict=True)
        ]
        + [
            (kind, EPOCHS, network, networks["dropout alone"][trial + 5], test_x, test_y, EPS)
            for kind in KINDS
            for trial, network in enumerate(networks[kind][:5])
        ],
    )
)
defence = average(runs, ["rounds", "network"])
defence.round(2).reset_index()
