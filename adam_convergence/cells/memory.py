# @name How long must Adam remember?
# @timeout 3600
MEMORIES = (0.9, 0.99, 0.999, 0.9999, 0.99999, 0.999999)
APART = (11, 101, 1001, 10001)


def rare(steps, apart, seed=None):
    """One large slope in every so many steps, the first of them or any one, and -10 in the others.
    They add up to +10, as in the paper."""
    if seed is None:
        large = np.arange(1, steps + 1) % apart == 1
    else:
        rounds = steps // apart + 1
        at = np.arange(rounds) * apart + np.random.default_rng(seed).integers(0, apart, rounds)
        large = np.zeros(steps, bool)
        large[at[at < steps]] = True
    return np.where(large, 10.0 * apart, -10.0)


remembered = pd.DataFrame(
    [
        {
            "one large slope in": apart,
            "beta 2": memory,
            "remembers about": round(1 / (1 - memory)),
            "ends at, the first": last_tenth(walk(0, rare(TURNS, apart), memory, 1.0)[0]),
            "any one of them": np.mean(
                [last_tenth(walk(0, rare(TURNS, apart, s), memory, 1.0)[0]) for s in range(5)]
            ),
            "with Adam's correction": last_tenth(walk(0, rare(TURNS, apart), memory, 1.0, True)[0]),
            "with steps a tenth as large": last_tenth(walk(0, rare(TURNS, apart), memory, 0.1)[0]),
        }
        for apart in APART
        for memory in MEMORIES
    ]
)
remembered.round(dict.fromkeys(remembered.columns[3:], 3))
