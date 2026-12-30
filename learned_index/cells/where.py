# @name Where the time goes, and finer models
@fast
def guess_only(index, keys, key, search):
    return guess(index, len(keys), key)[1]


@fast
def guess_and_look(index, keys, key, search):
    at = guess(index, len(keys), key)[1]
    return at + (keys[at] < key)


@fast
def from_guess(index, keys, key, search):
    """The paper's search: look at the guess first, then at one side of it."""
    j, at = guess(index, len(keys), key)
    low, high = max(at + index[3][j, 0], 0), min(at + index[3][j, 1], len(keys))
    if keys[at] < key:
        low = at + 1
    else:
        high = at
    return checked(keys, low, high, key, search(keys, low, max(low, high), key), search)


def unchecked(find, index, keys, times=5):
    """The time of a part of a lookup, which need not end at the right place."""
    places = np.random.default_rng(2).integers(0, len(keys), ASKED)
    asked, taken = keys[places], []
    visit(find, index, keys, jumping, asked[:100], places[:100], True)
    for _ in range(times):
        start = time.perf_counter()
        visit(find, index, keys, jumping, asked, places, True)
        taken.append((time.perf_counter() - start) / ASKED * 1e9)
    return min(taken)


rows, finer = [], []
for name in ("longitudes", "edit times", "log-normal"):
    some = fresh(keys[name])
    kind, each = fastest(name, "learned")["which"].removesuffix(" keys a model").split(", ")
    index = learned(some, kind, firsts[name, kind], int(each.replace(",", "")))
    off = index[3]
    rows.append(
        {
            "keys": name,
            "both models, ns": unchecked(guess_only, index, some),
            "... and one key, ns": unchecked(guess_and_look, index, some),
            "whole lookup, ns": nanoseconds(in_learned, index, some, 2, True),
            "... search without jumps, ns": nanoseconds(
                in_learned, index, some, 2, True, (steady,)
            ),
            "... starting at the guess, ns": nanoseconds(from_guess, index, some, 2, True),
            "keys searched, middle model": np.median(off[:, 1] - off[:, 0]),
            "keys searched, worst model": (off[:, 1] - off[:, 0]).max(),
        }
    )
    for each in (1_000, 250, 100):
        index = learned(some, kind, firsts[name, kind], each)
        took = nanoseconds(in_learned, index, some, 2, True)
        finer.append(
            {
                "keys": name,
                "keys a model": each,
                "MB": megabytes(index),
                "ns": took,
                "times as fast as the B-tree": fastest(name, "B-tree")["ns"] / took,
            }
        )
parts, finer = pd.DataFrame(rows).set_index("keys"), pd.DataFrame(finer)
parts.round(0).reset_index()
