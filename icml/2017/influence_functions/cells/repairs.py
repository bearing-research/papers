# @name Which mail to look at first
# @timeout 3600
DECAYS = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
first_box = Mail(0)
# The paper does not say how strongly it held the weights back. Take what gives its two scores,
# 97.6% right with all labels right and 88.8% with a tenth of them turned round.
settings = []
for decay in DECAYS:
    clean = first_box.right(first_box.learn(first_box.labels[: first_box.size], decay))
    turned = np.mean([repair(first_box, decay, n, ways=())[0]["right, %"] for n in range(3)])
    settings.append({"decay": decay, "all labels right": clean, "a tenth turned round": turned})
settings = pd.DataFrame(settings)
far = abs(settings["all labels right"] - 97.6) + abs(settings["a tenth turned round"] - 88.8)
PAPER_DECAY = settings["decay"][far.idxmin()]
repairs = pd.DataFrame(
    [
        row
        for n in range(10)
        for row in repair(first_box, PAPER_DECAY, n, checked=(0.05, 0.1, 0.2, 0.3))
    ]
)
settings.round({"all labels right": 1, "a tenth turned round": 1})
