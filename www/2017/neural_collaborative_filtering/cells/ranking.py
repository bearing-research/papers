# @name How a list is judged
def judge(scores):
    """Scores of shape (person, 100), the film left out first. Hits: how often it is in the first
    ten. Gain: the same, and worth more the higher it stands."""
    place = (scores[:, 1:] > scores[:, :1]).sum(1) + (scores[:, 1:] == scores[:, :1]).sum(1) // 2
    hit = place < 10
    return float(hit.mean()), float((hit / np.log2(place + 2)).mean())


def by_factors(mine, theirs, tilt, wanted):
    """Scores of some films for each person: a product of factors, and a number for each film."""
    return np.einsum("pf,pnf->pn", mine, theirs[wanted]) + tilt[wanted]


popular = np.bincount(seen[:, 1], minlength=films).astype(float)
results = {("popular films", 0): judge(popular[to_rank])}
pd.DataFrame([{"way": "popular films", "hits": results["popular films", 0][0]}])
