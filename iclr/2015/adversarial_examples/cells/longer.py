# @name The two that matter most, for longer
# @timeout 5400
LONG = 40


def one_long(kind, trial, x, y):
    units, options = KINDS[kind]
    return train(units, x, y, 200 + trial, epochs=LONG, **options)


long_jobs = [
    (kind, trial) for kind in ("dropout alone", "trained on attacks") for trial in range(5)
]
long_trained = side_by_side(one_long, [(*job, *pictures["digits"]["train"]) for job in long_jobs])
maxouts, defended = long_trained[:5], long_trained[5:]
