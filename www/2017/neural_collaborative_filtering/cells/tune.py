# @name Settings for the earlier ways, chosen on films held back
# @timeout 3600
from concurrent.futures import ThreadPoolExecutor


def bpr(factors, size, hold, most=100):
    return best_of(steps(factors, size, hold, 0, most), patience=4, every=2)


def eals(factors, nos, tilted, hold, most=100):
    return best_of(solved(factors, nos, tilted, hold, most), patience=4, every=2)


def product(factors, size, hold, unseen, most=256):
    return best_of(steps(factors, size, hold, unseen, most), patience=4, every=8)


TRIES = [
    *(("BPR", bpr, (size, hold)) for size in (0.01, 0.03, 0.1) for hold in (0.003, 0.01, 0.03)),
    *(
        ("eALS", eals, (nos, tilted, hold))
        for nos in (128, 256, 512)
        for tilted in (0.0, 0.4)
        for hold in (1, 3, 10)
    ),
    *(
        ("plain product", product, (size, hold, unseen))
        for size in (0.002, 0.005)
        for hold in (0.003, 0.005, 0.01)
        for unseen in (4, 8)
    ),
]
with ThreadPoolExecutor(4) as pool:
    scored = pool.map(lambda one: one[1](16, *one[2])[0], TRIES)
    tried = pd.DataFrame(
        [
            {"way": way, "settings": settings, "held back": s}
            for (way, _, settings), s in zip(TRIES, scored)
        ]
    )
tuned = tried.loc[tried.groupby("way")["held back"].idxmax()].set_index("way")["settings"].to_dict()
pd.DataFrame([{"way": way, "best settings": str(settings)} for way, settings in tuned.items()])
