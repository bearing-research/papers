# @name Train on pictures of clothes
# @timeout 5400
CLOTHES_EPS = 0.1


def one_for_clothes(kind, trial, x, y):
    units, options = KINDS[kind]
    return train(units, x, y, trial, eps=CLOTHES_EPS, **options)


clothes_jobs = [
    (kind, trial)
    for kind in ("dropout alone", "trained on attacks", "softmax")
    for trial in range(3)
]
clothes_networks = side_by_side(
    one_for_clothes, [(*job, *pictures["clothes"]["train"]) for job in clothes_jobs]
)
