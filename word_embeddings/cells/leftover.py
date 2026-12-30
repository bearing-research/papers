# @name Take one direction out: can it still be told?
from concurrent.futures import ThreadPoolExecutor

from sklearn.cluster import KMeans
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits


def still_told(vectors, direction, words, grouped=500, learned=1000, tested=4000):
    """Gonen and Goldberg's two tests, for any direction. Take the words that lean most each
    way, take the direction out of every vector, and see if the two sides can still be told:
    by sorting them into two groups, and by learning from some to answer for the rest."""
    along = vectors[words] @ direction
    order = words[np.argsort(along)]
    after = unit(vectors - np.outer(vectors @ direction, direction))
    ends = np.r_[order[:grouped], order[-grouped:]]
    side = np.arange(2 * grouped) >= grouped
    group = KMeans(2, n_init=10, random_state=0).fit_predict(after[ends])
    alike = (group == side).mean()
    half = (learned + tested) // 2
    ends = np.r_[order[:half], order[-half:]]
    side = np.arange(2 * half) >= half
    mixed = np.random.default_rng(0).permutation(2 * half)
    known, new = mixed[:learned], mixed[learned:]
    model = SVC().fit(after[ends[known]], side[known])
    return {
        "grouped right, %": 100 * max(alike, 1 - alike),
        "learned, right, %": 100 * model.score(after[ends[new]], side[new]),
    }


def try_directions(index, vectors, name, draws=20):
    rng = np.random.default_rng(0)
    neutral = np.array([i for w, i in index.items() if w not in MAYBE_GENDERED])
    spelled = list(index)
    tries = [("gender", "the ten pairs", gender_direction(index, vectors))]
    for i in range(draws):
        tries.append(("random direction", str(i + 1), unit(rng.normal(size=vectors.shape[1]))))
    for _ in range(draws):  # two of the 5,000 most frequent neutral words, in place of she, he
        a, b = (spelled[i] for i in rng.choice(neutral[:5000], 2, replace=False))
        tries.append(("two random words", f"{a} - {b}", difference(index, vectors, a, b)))
    # The same numbers, dealt out again among the words, so that no direction means anything.
    dealt = unit(rng.permuted(vectors, axis=0))
    with threadpool_limits(1), ThreadPoolExecutor(4) as pool:
        out = list(pool.map(lambda t: still_told(vectors, t[2], neutral), tries))
        tries.append(("numbers dealt out again", "", tries[1][2]))
        out.append(still_told(dealt, tries[1][2], neutral))
    return [
        {"embedding": name, "taken out": kind, "which": which, **o}
        for (kind, which, _), o in zip(tries, out, strict=True)
    ]


leftover = pd.DataFrame([row for name, e in original.items() for row in try_directions(*e, name)])
TESTS = ["grouped right, %", "learned, right, %"]
by_kind = leftover.groupby(["embedding", "taken out"], sort=False)
summary = by_kind[TESTS].mean().round(1)
for test in TESTS:
    low, high = by_kind[test].min(), by_kind[test].max()
    summary[f"{test}: range"] = [
        f"{a:.0f} to {b:.0f}" if a < b else "" for a, b in zip(low, high, strict=True)
    ]
summary.reset_index()
