# @name Five hundred columns of noise
from scipy.stats import kurtosis

NOISE = {
    "none": None,
    "flat": lambda draw, shape: draw.uniform(size=shape),
    "long tails": lambda draw, shape: draw.lognormal(size=shape),
}


def steepest(columns):
    """Let a tree use only the columns of its sample with the highest kurtosis: the ones with a few
    values far out."""

    def pick(sample):
        steep = np.nan_to_num(kurtosis(sample, axis=0), nan=-np.inf)
        return np.argsort(-steep)[:columns]

    return pick


def with_noise(name, kind, seed):
    x, odd = tables[name]
    draw = np.random.default_rng(seed)
    if NOISE[kind] is None:
        return {"table": name, "noise": kind, "isolation forest": auc(isolation(x, seed), odd)}
    wide = np.hstack([x, NOISE[kind](draw, (len(x), 506))])
    return {
        "table": name,
        "noise": kind,
        "isolation forest": auc(isolation(wide, seed), odd),
        "... picking columns": auc(isolation(wide, seed, pick=steepest(x.shape[1])), odd),
        "distance": auc(distance(wide, jobs=1), odd) if seed < 3 else np.nan,
    }


noisy = pd.DataFrame(
    side_by_side(
        with_noise,
        [
            (name, kind, s)
            for name in ("Mammography", "Annthyroid")
            for kind in NOISE
            for s in SEEDS
        ],
    )
)
noisy = noisy.groupby(["table", "noise"], sort=False).mean()
for name in ("Mammography", "Annthyroid"):
    noisy.loc[(name, "none"), "distance"] = compared.loc[name, "distance"]
noisy.round(3).reset_index()
