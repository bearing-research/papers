# @name What else scores well?
from scipy.cluster.vq import kmeans2

centers = kmeans2(learned, 1000, iter=20, minit="points", rng=np.random.default_rng(0))[0]
rng = np.random.default_rng(1)
others = {
    "made digits, long game": digit_games["long game"][0][DIGITS.rounds],
    "real digits": learned[rng.permutation(len(learned))[:10000]],
    "1,000 averages of real digits": centers.astype(np.float32),
}
fooled = pd.DataFrame([{"scored": name} | window_score(some) for name, some in others.items()])
fooled.round(2)
