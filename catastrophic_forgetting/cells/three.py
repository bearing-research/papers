# @name Three tasks, guarded in three ways
# @timeout 3600
PLAIN = ("plain", 0.1, {})
SPRINGS = [
    ("equal springs", 0.1, {"keep": "equal", "strength": s}) for s in (1e-4, 1e-3, 1e-2, 1e-1)
]
EWC = [("EWC", 0.5, {"keep": "important", "strength": s}) for s in (1, 10, 30, 100, 1000)]


def three_tasks(job):
    method, rate, how = job
    history, _ = learn(shuffled(digits, 3), rate, looks=2, **how)
    return history.assign(method=method, strength=how.get("strength", 0))


three = pd.concat(side_by_side(three_tasks, [PLAIN, *SPRINGS, *EWC]), ignore_index=True)
three_ends = (
    three[three["epoch"] == PASSES * three["learned"]]
    .assign(task=lambda t: t["task"].map({1: "A", 2: "B", 3: "C"}))
    .pivot(index=["method", "strength", "task"], columns="learned", values="right")
    .set_axis(["after A", "after B", "after C"], axis=1)
    .reset_index()
)
three_ends.round({c: 1 for c in three_ends if c.startswith("after")})
