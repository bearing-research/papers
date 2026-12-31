# @name Or just count
# @timeout 3600
COUNTED = 20_000  # the most frequent words: a table of all pairs has to fit in memory


@njit(parallel=True)
def neighbours(row, keep, size, window, seed=1):
    """How often each two words stand near each other. Near ones count more, as they do for a
    window whose width is drawn by chance."""
    threads = 4
    table = np.zeros((size, size), np.float32)
    for block in prange(threads):
        # Each thread fills its own rows of the table, and reads all of the text.
        low, high = block * size // threads, (block + 1) * size // threads
        dice, held, at = np.uint64(seed), np.empty(1000, np.int64), 0
        while at < len(row):
            length = 0
            while at < len(row) and length < 1000:
                word = row[at]
                at += 1
                if word < 0:
                    break
                dice = dice * np.uint64(25214903917) + np.uint64(11)
                if keep[word] * 65536 > (dice >> np.uint64(16)) & np.uint64(0xFFFF):
                    held[length] = word
                    length += 1
            for here in range(length):
                word = held[here]
                if low <= word < high:
                    for there in range(max(0, here - window), min(length, here + window + 1)):
                        if there != here and held[there] < size:
                            far = abs(there - here)
                            table[word, held[there]] += (window + 1 - far) / window
    return table


def main_directions(table, many, rounds=4):
    """The strongest directions of a large table, from a few passes over it (Halko, 2011)."""
    draws = np.random.default_rng(0).standard_normal((table.shape[1], many + 50))
    some, _ = np.linalg.qr(table @ draws.astype(np.float32))
    for _ in range(rounds):
        other, _ = np.linalg.qr(table.T @ some)
        some, _ = np.linalg.qr(table @ other)
    left, strength, _ = np.linalg.svd(some.T @ table, full_matrices=False)
    return (some @ left)[:, :many], strength[:many]


share = plain.counts / plain.counts.sum()
keep = np.minimum(1, np.sqrt(Way().leave_out / share)).astype(np.float32)
table = neighbours(plain.row, keep, COUNTED, 5)
by_word, by_near = table.sum(axis=1), table.sum(axis=0) ** 0.75
with np.errstate(divide="ignore"):
    table = np.log(table * by_near.sum() / by_word[:, None] / by_near)
table = np.maximum(table, 0)
left, strength = main_directions(table, 100)
counted = (left * np.sqrt(strength)).astype(np.float32)
del table
known = (asked < COUNTED).all(axis=1)
against = pd.DataFrame(
    [
        {"words from": name}
        | {
            "grammar": 100 * right[grammar[known]].mean(),
            "meaning": 100 * right[~grammar[known]].mean(),
        }
        | {"all": 100 * right.mean(), "all, by the third word alone": 100 * third.mean()}
        for name, some in {"counting": counted, **vectors}.items()
        for right in [answers(some[:COUNTED], asked[known])]
        for third in [answers(some[:COUNTED], asked[known], only_third=True)]
    ]
)
print(f"{known.sum():,} questions have only the {COUNTED:,} most frequent words")
against.round(1)
