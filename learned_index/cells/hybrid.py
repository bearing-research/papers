# @name Give the hard parts to a B-tree
# @timeout 3600
THRESHOLD = 128


@njit
def spans(index, keys):
    """The first and the last key that each model of the second stage gets."""
    span = np.zeros((len(index[2]), 2), "i8")
    for i in range(len(keys)):
        j = guess(index, len(keys), keys[i])[0]
        if span[j, 1] == 0:
            span[j, 0] = i
        span[j, 1] = i + 1
    return span


def hybrid(index, keys, page):
    """Replace each model that is ever off by more than the threshold by a B-tree of its keys."""
    span = spans(index, keys)
    hard = np.abs(index[3]).max(axis=1) > THRESHOLD
    share = (span[hard, 1] - span[hard, 0]).sum() / len(keys)
    if share > 1:
        # The first model does not rise everywhere, so that lines get keys from far apart, and
        # their trees would hold most keys many times.
        return None, share
    where = np.zeros((len(hard), 4), "i8")
    inner, starts = [keys[:0]], [np.zeros(1, "i8")]
    before = depth = 0
    for j in np.flatnonzero(hard):
        begin, end = span[j]
        _, nodes, levels = b_tree(keys[begin:end], page)
        inner.append(nodes)
        starts.append(levels + before)
        where[j] = begin, end, 1 + depth, 1 + depth + len(levels)
        before, depth = before + len(nodes), depth + len(levels)
    return (*index, where, np.concatenate(inner), np.concatenate(starts), page), share


@fast
def in_hybrid(index, keys, key, search):
    j, at = guess(index, len(keys), key)
    where = index[4]
    if where[j, 1]:
        low, high = where[j, 0], where[j, 1]
        tree = index[7], index[5], index[6][where[j, 2] : where[j, 3]]
        found = low + in_tree(tree, keys[low:high], key, search)
    else:
        low, high = max(at + index[3][j, 0], 0), min(at + index[3][j, 1], len(keys))
        found = search(keys, low, high, key)
    return checked(keys, low, high, key, found, search)


rows = []
for name, some in keys.items():
    tree = fastest(name, "B-tree")["which"]
    page = int(tree.split()[0])
    built = {
        (kind, each): hybrid(learned(some, kind, firsts[name, kind], each), some, page)
        for each in EACH
        for kind in FIRST
    }
    built = {one: (index, share) for one, (index, share) in built.items() if index is not None}
    finders = {one: (in_hybrid, index) for one, (index, _) in built.items()}
    kind, each = side_by_side(finders, some, 1, True, rounds=3).median().idxmin()
    index, share = built[kind, each]
    timed = side_by_side(
        {"hybrid": (in_hybrid, index), "B-tree": (in_tree, b_tree(some, page))}, some, 2, True
    )
    ratio = timed["hybrid"] / timed["B-tree"]
    rows.append(
        {
            "keys": name,
            "hybrid": f"{kind}, {each:,} keys a model",
            "B-tree": tree,
            "keys in B-trees, %": 100 * share,
            "MB": megabytes(index),
            "hybrid, ns": timed["hybrid"].median(),
            "B-tree, ns": timed["B-tree"].median(),
            "share of the B-tree's time": timed["hybrid"].median() / timed["B-tree"].median(),
            "... in the best round": ratio.min(),
            "... in the worst": ratio.max(),
        }
    )
hybrids = pd.DataFrame(rows).set_index("keys")
hybrids.round({column: 0 if "ns" in column else 2 for column in hybrids.columns}).reset_index()
