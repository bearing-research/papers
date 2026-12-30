# @name How exact must the step size be?
# Of the ten sizes, each about three times the last: how many end within 10% of the lowest
# cost that any method reached?
goals = ends.groupby("task")["cost"].min()
near = ends.assign(near=ends["cost"] <= 1.1 * ends["task"].map(goals))
tuning = (
    near.groupby(["task", "method", "shrinking steps"])["near"]
    .sum()
    .unstack(["task", "shrinking steps"])
    .rename(columns={True: "steps shrink", False: "steps do not"})
)
tuning.columns = [f"{task}, {how}" for task, how in tuning.columns]
tuning["of 40"] = tuning.sum(axis=1)
tuning = tuning.sort_values("of 40", ascending=False)
tuning.reset_index()
