# @name Four ways to learn, with and without the frequent words
import matplotlib.pyplot as plt

plt.style.use("strata")
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
places = {name: -n for n, name in enumerate(WAYS)}
for color, (part, some) in zip(("C1", "C0"), ways.groupby("left out"), strict=True):
    label = "frequent words left out" if part else "all words"
    for ax, what in ((left, "all"), (right, "minutes")):
        ax.scatter(some[what], some["way"].map(places), color=color, s=60, alpha=0.8, label=label)
left.set_yticks(list(places.values()), list(places))
left.set(xlabel="questions answered right, %", title="Analogies")
right.set(xlabel="minutes to learn", title="Time")
right.set_xlim(left=0)
left.legend(loc="lower center", bbox_to_anchor=(1.0, -0.45), ncols=2)
fig
