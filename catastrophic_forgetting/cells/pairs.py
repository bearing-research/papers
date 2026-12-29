# @name Digits learned two at a time
# @timeout 1800
PAIRS = [
    ("plain", 0.1, {}),
    ("EWC, strength 30", 0.1, {"keep": "important", "strength": 30}),
    ("EWC, strength 1,000", 0.1, {"keep": "important", "strength": 1000}),
    ("EWC, strength 100,000", 0.1, {"keep": "important", "strength": 100_000}),
    ("100 stored", 0.1, {"keep": 100}),
]


def five_pairs(job):
    method, rate, how = job
    history, _ = learn(two_at_a_time(digits), rate, **how)
    return history[history["learned"] == 5].assign(method=method)


pairs = pd.concat(side_by_side(five_pairs, PAIRS)).pivot(
    index="method", columns="task", values="right"
)
pairs.columns = [f"{2 * n - 2} or {2 * n - 1}" for n in pairs.columns]
pairs = pairs.loc[[name for name, *_ in PAIRS]]
pairs["average"] = pairs.mean(axis=1)
pairs.round(1).reset_index()
