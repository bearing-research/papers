# @name Every setting, on photos
# @timeout 7200
PHOTO_LAYERS = ((27, 32), (288, 32), (2048, 64), (64, 10))
PHOTO_STEPS = 6000


def try_photos(what, name, memory, size, seed, looks=1):
    return learn(
        name, memory, size, seed, PHOTO_LAYERS, pictures["photos"], PHOTO_STEPS, False, looks
    )


PHOTO_SETTINGS = [
    ("photos", name, memory, size)
    for name in ("Adam", "AMSGrad")
    for memory in (0.99, 0.999)
    for size in (0.0005, 0.001, 0.002, 0.004, 0.008)
]
photo_ends = side_by_side(try_photos, [(*one, 100) for one in PHOTO_SETTINGS])
photo_tried = pd.DataFrame(
    [(*one, float(seen[-1, 0])) for one, seen in zip(PHOTO_SETTINGS, photo_ends, strict=True)],
    columns=["what", "rule", "beta 2", "step size", "training loss"],
)
photo_tried.pivot_table(
    index=["rule", "beta 2"], columns="step size", values="training loss"
).round(4).reset_index()
