# @name The paper's two problems
# @timeout 3600
TURNS, CHANCES = 7_000_000, 10_000_000
SIZES = (0.1, 0.3, 1.0, 3.0, 10.0)  # The paper does not say how large its steps are.


def last_tenth(values):
    return float(values[-len(values) // 10 :].mean())


turned = {
    (name, size): walk(number, in_turn(TURNS), 0.99, size)
    for number, name in enumerate(RULES)
    for size in SIZES
}
chanced = {
    (name, size): [walk(number, by_chance(CHANCES, seed), 0.99, size) for seed in range(10)]
    for number, name in enumerate(RULES)
    for size in SIZES
}
worst = pd.DataFrame(
    [
        {
            "rule": name,
            "step size": size,
            "in turn: ends at": last_tenth(turned[name, size][0]),
            "average regret": turned[name, size][1][-1],
            "its fall in the last tenth, %": 100
            * (1 - turned[name, size][1][-1] / turned[name, size][1][-len(places) // 10]),
            "by chance: ends at, lowest": min(last_tenth(p) for p, _ in chanced[name, size]),
            "highest": max(last_tenth(p) for p, _ in chanced[name, size]),
        }
        for (name, size), (places, _) in turned.items()
    ]
)
worst.round(3)
