# @name A forest that cuts at random
from scipy.stats import rankdata

ROWS, TREES = 256, 100


def depth_left(count):
    """The cuts it takes on average to tell apart this many rows: c(n) in the paper."""
    count = np.asarray(count, float)
    harmonic = np.log(np.maximum(count - 1, 1)) + 0.5772156649
    return np.where(
        count > 2, 2 * harmonic - 2 * (count - 1) / np.maximum(count, 1), np.where(count == 2, 1, 0)
    )


def grow(sample, draw, columns=None):
    """One tree. Pick a column at random, cut it at random between its smallest and largest value,
    and do the same on both sides, until every row is alone or the tree is as deep as a balanced
    one would be. Places 2i + 1 and 2i + 2 are the two sides of place i; at the bottom is how many
    cuts it took to get there."""
    height = int(np.ceil(np.log2(len(sample))))
    column = np.zeros(2**height - 1, int)
    cut = np.full(2**height - 1, np.inf)  # Where nothing was cut, every row goes the same way.
    cuts = np.zeros(2**height)
    todo = [(0, 0, np.arange(len(sample)))]
    while todo:
        place, depth, rows = todo.pop()
        low, high = sample[rows].min(axis=0), sample[rows].max(axis=0)
        varied = np.flatnonzero(high > low)
        if columns is not None:
            varied = np.intersect1d(varied, columns)
        if depth == height or len(rows) == 1 or not len(varied):
            first = (place + 1) * 2 ** (height - depth) - 2**height
            cuts[first] = depth + depth_left(len(rows))
            continue
        chosen = draw.choice(varied)
        column[place] = chosen
        # Above the smallest value, or no row would be left on the other side.
        above = np.nextafter(low[chosen], high[chosen])
        cut[place] = max(draw.uniform(low[chosen], high[chosen]), above)
        right = sample[rows, chosen] >= cut[place]
        todo += [
            (2 * place + 1, depth + 1, rows[~right]),
            (2 * place + 2, depth + 1, rows[right]),
        ]
    return column, cut, cuts


def cuts_needed(tree, table):
    """How many cuts it takes to get each row alone."""
    column, cut, cuts = tree
    place, rows = np.zeros(len(table), int), np.arange(len(table))
    while (len(cuts) - 1) > place[0]:
        place = 2 * place + 1 + (table[rows, column[place]] >= cut[place])
    return cuts[place - len(cuts) + 1]


def isolation(table, seed, learn_from=None, rows=ROWS, trees=TREES, pick=None):
    """The paper's score for every row: near 1 if it takes few cuts to get it alone, 0.5 if as many
    as for any other. *learn_from* is what the trees are grown on, if not on the table itself, and
    *pick* says which columns a tree may use, given its sample."""
    learn_from = table if learn_from is None else learn_from
    if not (np.isfinite(table).all() and np.isfinite(learn_from).all()):
        raise ValueError("fill in or drop missing values first: a tree cannot cut them")
    draw = np.random.default_rng(seed)
    rows, total = min(rows, len(learn_from)), np.zeros(len(table))
    for _ in range(trees):
        sample = learn_from[draw.choice(len(learn_from), rows, replace=False)]
        total += cuts_needed(grow(sample, draw, pick and pick(sample)), table)
    return 2 ** (-total / trees / depth_left(rows))


def auc(score, odd):
    """The chance that an anomaly scores higher than an ordinary row; ties count as half."""
    rank = rankdata(score)
    return float((rank[odd].mean() - (odd.sum() + 1) / 2) / (~odd).sum())
