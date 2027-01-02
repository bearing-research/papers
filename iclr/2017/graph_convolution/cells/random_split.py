# @name A split at random
def random_split(label, seed):
    """As many papers as the paper's split has, drawn at random: 20 a class, 500, and 1,000."""
    order = np.random.default_rng([seed, 1]).permutation(np.flatnonzero(label >= 0))
    learn = np.concatenate([order[label[order] == c][:20] for c in range(label.max() + 1)])
    others = order[~np.isin(order, learn)]
    return learn, others[:500], others[500:1500]
