# @name Where the time goes, and finer models
# @timeout 3600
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


def unchecked(find, index, keys):
    """The time of a part of a lookup, which need not end at the right place."""
    places = np.random.default_rng(2).integers(0, len(keys), ASKED)
    asked = keys[places]
    visit(find, index, keys, jumping, asked[:100], places[:100], True)
    start = time.perf_counter()
    visit(find, index, keys, jumping, asked, places, True)
    return (time.perf_counter() - start) / ASKED * 1e9


rows, finer = [], []
for name in ("longitudes", "edit times", "log-normal"):
    some = keys[name]
    model, tree = [fastest(name, sort)["which"] for sort in ("learned", "B-tree")]
    kind, each = model.removesuffix(" keys a model").split(", ")
    index = learned(some, kind, firsts[name, kind], int(each.replace(",", "")))
    timed = []
    for _ in range(ROUNDS):
        copy = np.array(some)
        timed.append(
            {
                "both models, ns": unchecked(guess_only, index, copy),
                "... and one key, ns": unchecked(guess_and_look, index, copy),
                "whole lookup, ns": nanoseconds(in_learned, index, copy, 2, True),
                "... search without jumps, ns": nanoseconds(
                    in_learned, index, copy, 2, True, (steady,)
                ),
                "... starting at the guess, ns": nanoseconds(from_guess, index, copy, 2, True),
            }
        )
    off = index[3][:, 1] - index[3][:, 0]
    rows.append(
        {
            "keys": name,
            **pd.DataFrame(timed).median(),
            "keys searched, middle model": np.median(off),
            "keys searched, worst model": off.max(),
        }
    )
    models = {each: learned(some, kind, firsts[name, kind], each) for each in (1_000, 250, 100)}
    finders = {each: (in_learned, index) for each, index in models.items()}
    finders["B-tree"] = in_tree, b_tree(some, int(tree.split()[0]))
    timed = side_by_side(finders, some, 2, True).median()
    for each, index in models.items():
        finer.append(
            {
                "keys": name,
                "keys a model": each,
                "MB": megabytes(index),
                "ns": timed[each],
                "times as fast as the B-tree": timed["B-tree"] / timed[each],
            }
        )
parts, finer = pd.DataFrame(rows).set_index("keys"), pd.DataFrame(finer)
parts.round(0).reset_index()
