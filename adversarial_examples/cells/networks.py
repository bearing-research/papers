# @name Seven kinds of training, on the digits
# @timeout 5400
MAXOUT = [240, 240]
KINDS = {
    "dropout alone": (MAXOUT, {}),
    "trained on attacks": (MAXOUT, {"extra": "attack"}),
    "noise, random signs": (MAXOUT, {"extra": "signs"}),
    "noise, uniform": (MAXOUT, {"extra": "uniform"}),
    "small L1 decay": (MAXOUT, {"decay": 0.00025}),
    "softmax": ([], {}),
    "softmax, trained on attacks": ([], {"extra": "attack"}),
}


def one_network(kind, trial, x, y):
    units, options = KINDS[kind]
    return train(units, x, y, trial, **options)


# Twelve of the plain one, which are asked together later.
HOW_MANY = {"dropout alone": 12, "softmax": 5, "softmax, trained on attacks": 5}
wanted = [(kind, trial) for kind in KINDS for trial in range(HOW_MANY.get(kind, 3))]
trained = side_by_side(one_network, [(*job, *pictures["digits"]["train"]) for job in wanted])
networks = {kind: [] for kind in KINDS}
for (kind, _), network in zip(wanted, trained, strict=True):
    networks[kind].append(network)
