# @name One network's attack on the others
def compare(given, other, y, name):
    """Of the examples that fool the first model: how often they fool another, and how often the
    two then give the same wrong answer. *shuffled* is how often they would if the other's wrong
    answers were dealt out anew among digits of the same kind."""
    both = (given != y) & (other != y)
    a, b, kind = given[both], other[both], y[both]
    shuffled = 0.0
    for digit in range(10):
        mine, theirs = (np.bincount(v[kind == digit], minlength=10) for v in (a, b))
        shuffled += (mine / len(a) * theirs / max(theirs.sum(), 1)).sum()
    return {
        "asked": name,
        "wrong, %": float((other != y).mean() * 100),
        "the same wrong answer, %": float((a == b).mean() * 100),
        "if shuffled, %": float(shuffled * 100),
    }


def answers_of(network, x):
    return scores(network, x)[0].argmax(axis=1)


half = len(pictures["digits"]["train"][1]) // 2
first_half, second_half = (
    tuple(part[side] for part in pictures["digits"]["train"])
    for side in (slice(None, half), slice(half, None))
)
apart = side_by_side(
    train,
    [(MAXOUT, *first_half, 100 + trial) for trial in range(4)]
    + [([], *second_half, 100 + trial) for trial in range(4)],
)

rows = []
for trial in range(5):
    source = maxouts[trial]
    x = fast_sign(source, test_x, test_y)
    given = answers_of(source, x)
    for name, other in (
        ("another maxout network", answers_of(maxouts[(trial + 1) % 5], x)),
        ("softmax", answers_of(networks["softmax"][trial], x)),
        ("RBF network", distances(rbfs[trial], x).argmin(axis=1)),
    ):
        rows.append(compare(given, other, test_y, name))
for source, other in zip(apart[:4], apart[4:], strict=True):
    x = fast_sign(source, test_x, test_y)
    rows.append(
        compare(
            answers_of(source, x), answers_of(other, x), test_y, "softmax, other half of the data"
        )
    )
transfer = average(rows, "asked")
transfer.round(1).reset_index()
