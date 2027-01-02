# @name What is left of the stereotypes people report
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold

PENALTIES = np.logspace(-2, 3, 11)


def guess_ratings(vectors, ratings, times=20):
    """Learn people's ratings from nine tenths of the occupations, and guess the rest."""
    scores = []
    for seed in range(times):
        folds = KFold(10, shuffle=True, random_state=seed)
        guess = cross_val_predict(RidgeCV(PENALTIES), vectors, ratings, cv=folds)
        scores.append(spearmanr(guess, ratings)[0])
    return np.mean(scores)


def guess_leaning(index, before, after, gender, jobs):
    """Learn from other words which way a word leaned, and guess it for the occupations."""
    others = [i for w, i in index.items() if w not in MAYBE_GENDERED and w not in occupations.index]
    model = RidgeCV(PENALTIES).fit(after[others], before[others] @ gender)
    return model.predict(after[[index[w] for w in jobs]])


def likely_range(a, b, draws=2000):
    """Where the rank correlation falls in 95% of samples of the same occupations."""
    rng = np.random.default_rng(0)
    some = [rng.integers(len(a), size=len(a)) for _ in range(draws)]
    return np.percentile([spearmanr(a[s], b[s])[0] for s in some], [2.5, 97.5])


def left_for_people(name):
    index, before = original[name]
    after, gender = fixed[name]["hard"], gender_direction(index, before)
    jobs = [w for w in neutral_jobs.index if w in index]
    rows = [index[w] for w in jobs]
    ratings = occupations.loc[jobs, "stereotype"].to_numpy()
    guessed = guess_leaning(index, before, after, gender, jobs)
    leaning = {"as trained": before[rows] @ gender, "debiased": guessed}
    given = [
        (GIVEN, vectors, spearmanr(guess, ratings)[0], *likely_range(guess, ratings))
        for vectors, guess in leaning.items()
    ]
    taught = [
        (TAUGHT, vectors, guess_ratings(v[rows], ratings), None, None)
        for vectors, v in (("as trained", before), ("debiased", after))
    ]
    columns = ["guessed from", "vectors", "agrees with people", "low", "high"]
    table = pd.DataFrame(given + taught, columns=columns)
    table.insert(0, "occupations", len(jobs))
    return table


# Two ways to guess. After the fix the leaning itself is 0, so it is guessed from the rest.
GIVEN, TAUGHT = "the word's leaning to she", "other occupations' ratings"
people = pd.concat({name: left_for_people(name) for name in original}, names=["embedding", None])
people = people.reset_index("embedding").reset_index(drop=True)
people.round(2)
