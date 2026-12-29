# @name Digits learned two at a time
# @timeout 1800
PAIRS = [
    ("plain", 0.1, {}),
    ("EWC, strength 30", 0.1, {"keep": "important", "strength": 30}),
    *(
        (f"EWC, strength {strength:,}", 0.1, {"keep": "important", "strength": strength})
        for strength in (100_000, 1_000_000, 10_000_000, 100_000_000)
    ),
    ("100 stored", 0.1, {"keep": 100}),
]


def five_pairs(job):
    (method, rate, how), seed = job
    history, _ = learn(two_at_a_time(digits), rate, seed=seed, **how)
    return history.assign(method=method)


# The end differs a lot from one start to the next, so this is the average of three.
jobs = [(pair, seed) for pair in PAIRS for seed in range(3)]
pair_runs = pd.concat(side_by_side(five_pairs, jobs), ignore_index=True)
pairs = pair_runs[pair_runs["learned"] == 5].pivot_table(
    index="method", columns="task", values="right"
)
pairs.columns = [f"{2 * n - 2} or {2 * n - 1}" for n in pairs.columns]
pairs = pairs.loc[[name for name, *_ in PAIRS]]
pairs["average"] = pairs.mean(axis=1)
pairs.round(1).reset_index()
