# @name Ten tasks in a row
# @timeout 7200
from itertools import pairwise

MANY = 10
# What two numbers for each weight take up, in bytes, and how many pictures of each task fit in
# that. A pixel is one byte, and so is the label.
PICTURE_BYTES = 784 + 1
SPRING_BYTES = 2 * 4 * sum(wide * high + high for wide, high in pairwise(SIZES))
SAME_MEMORY = SPRING_BYTES // PICTURE_BYTES // MANY
SPRINGS_30 = {"keep": "important", "strength": 30}
TEN = [
    ("digits", "EWC", 0.5, SPRINGS_30),
    ("digits", "EWC", 0.1, SPRINGS_30),
    ("digits", "plain", 0.1, {}),
    ("digits", "plain", 0.5, {}),
    ("digits", "dropout", 0.1, {"keep": "dropout"}),
    ("digits", "100 stored", 0.2, {"keep": 100}),
    ("digits", "same memory stored", 0.2, {"keep": SAME_MEMORY}),
    ("digits", "2,000 stored", 0.2, {"keep": 2000}),
    ("clothes", "EWC", 0.2, SPRINGS_30),
    ("clothes", "plain", 0.1, {}),
    ("clothes", "same memory stored", 0.2, {"keep": SAME_MEMORY}),
]


def ten_tasks(job):
    pictures, method, rate, how = job
    tasks = shuffled({"digits": digits, "clothes": clothes}[pictures], MANY)
    # At the higher rate, plain training blows up. The table shows it, so no warning is needed.
    with np.errstate(over="ignore", invalid="ignore"):
        history, _ = learn(tasks, rate, **how)
    return history.assign(pictures=pictures, method=method, rate=rate)


ten = pd.concat(side_by_side(ten_tasks, TEN), ignore_index=True)
# After each task: how many of the test pictures of all the tasks so far are right.
growth = (
    ten.groupby(["pictures", "method", "rate", "learned"])["right"]
    .mean()
    .unstack()
    .loc[[(p, m, r) for p, m, r, _ in TEN]]
)
growth.columns = [f"{n} tasks" if n > 1 else "1 task" for n in growth.columns]
growth.round(1).reset_index()
