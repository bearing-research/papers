# @name The paper's two ways to take gender out
def hard_debias(index, vectors, gendered=GENDERED, equal_pairs=EQUAL_PAIRS, pairs=PAIRS):
    """Neutralize: words not gendered by definition lose the gender direction. Equalize: the
    two words of a pair such as grandmother and grandfather come to differ in it alone."""
    gender = gender_direction(index, vectors, pairs)
    out = vectors.copy()
    neutral = np.array([w not in gendered for w in index])
    out[neutral] -= np.outer(out[neutral] @ gender, gender)
    out = unit(out)
    for a, b in equal_pairs:
        if a in index and b in index:
            a, b = index[a], index[b]
            middle = (out[a] + out[b]) / 2
            middle -= (middle @ gender) * gender
            side = np.sign((out[a] - out[b]) @ gender) * np.sqrt(1 - middle @ middle)
            out[a], out[b] = middle + side * gender, middle - side * gender
    return out


def soft_debias(index, vectors, strength=0.2, gendered=GENDERED, pairs=PAIRS, steps=1000):
    """One linear map T for all words. It keeps their inner products, and `strength` says how
    much the neutral words' part along gender counts against that. With X = T'T the paper's
    goal is quadratic in X, so conjugate gradients solve it."""
    gender = gender_direction(index, vectors, pairs)
    neutral = vectors[[w not in gendered for w in index]]
    sizes, axes = np.linalg.eigh(vectors.T @ vectors)
    weight = np.outer(sizes, sizes)
    spread = axes.T @ (neutral.T @ neutral) @ axes
    along = np.outer(axes.T @ gender, axes.T @ gender)

    def slope(x):
        return weight * x + strength / 2 * (spread @ x @ along + along @ x @ spread)

    x = np.eye(len(sizes))
    left = weight * x - slope(x)
    step = left / weight
    size = first = (left * step).sum()
    for _ in range(steps):
        moved = slope(step)
        by = size / (step * moved).sum()
        x, left = x + by * step, left - by * moved
        size, before = (left * left / weight).sum(), size
        if size < 1e-18 * first:
            break
        step = left / weight + size / before * step
    else:
        raise ValueError("the soft fix did not settle: try more steps")
    values, turned = np.linalg.eigh(axes @ x @ axes.T)
    if values.min() < -1e-9:
        raise ValueError("no linear map gives this answer: try another strength")
    return unit(vectors @ (turned * np.sqrt(values.clip(0))) @ turned.T)


fixed = {
    name: {
        "as trained": vectors,
        "hard": hard_debias(index, vectors),
        "soft": soft_debias(index, vectors),
    }
    for name, (index, vectors) in original.items()
}


def direct_bias(index, vectors, gender, words=occupations.index):
    """The paper's measure: how far words that should be neutral lean, either way."""
    return lean(index, vectors, words, gender).abs().mean()


bias = pd.DataFrame(
    {
        name: {
            fix: direct_bias(original[name][0], v, gender_direction(*original[name]))
            for fix, v in fixes.items()
        }
        for name, fixes in fixed.items()
    }
).rename_axis("fix")
bias.round(4).reset_index()
