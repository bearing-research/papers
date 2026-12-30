# @name Fit every label exactly
from scipy.linalg import cholesky, solve_triangular

TILE = 5000  # pictures at a time


def alike(a, b, width):
    """1 for the same picture, falling to 0 as two get further apart than the width."""
    apart = a @ b.T
    apart *= -2
    apart += (a * a).sum(axis=1)[:, None]
    apart += (b * b).sum(axis=1)
    apart /= -2 * np.float32(width) ** 2
    return np.exp(np.minimum(apart, 0, out=apart), out=apart)


def factor(x, width):
    """The table of how alike all pictures are, as a lower triangle times its mirror image.

    The table is symmetric, so half of it is kept, in tiles, and each is worked on in place.
    """
    parts = [x[i : i + TILE] for i in range(0, len(x), TILE)]
    count = len(parts)
    tiles = {(i, j): alike(parts[i], parts[j], width) for i in range(count) for j in range(i + 1)}
    for j in range(count):
        tiles[j, j] = cholesky(tiles[j, j], lower=True, overwrite_a=True)
        for i in range(j + 1, count):
            tiles[i, j] = solve_triangular(tiles[j, j], tiles[i, j].T, lower=True).T
        for i in range(j + 1, count):
            for k in range(j + 1, i + 1):
                tiles[i, k] -= tiles[i, j] @ tiles[k, j].T
    return tiles


def solve(tiles, wanted):
    """How much each picture counts, so that every training answer is the one wanted."""
    given = [wanted[i : i + TILE].astype("f4") for i in range(0, len(wanted), TILE)]
    count = len(given)
    for i in range(count):
        for j in range(i):
            given[i] -= tiles[i, j] @ given[j]
        given[i] = solve_triangular(tiles[i, i], given[i], lower=True)
    for i in reversed(range(count)):
        for j in range(i + 1, count):
            given[i] -= tiles[j, i].T @ given[j]
        given[i] = solve_triangular(tiles[i, i], given[i], lower=True, trans="T")
    return np.concatenate(given)


def answers(x, new, counts, width):
    """The class with the highest score, for each new picture."""
    return np.concatenate(
        [(alike(new[i : i + 1000], x, width) @ counts).argmax(1) for i in range(0, len(new), 1000)]
    )


def exact_fit(train, test, width):
    """% wrong on 10,000 of the training pictures and on new ones, with every label fitted."""
    x, y = train
    counts = solve(factor(x, width), np.eye(10)[y])
    some = x[:10_000], y[:10_000]
    return [100 * np.mean(answers(x, new, counts, width) != real) for new, real in (some, test)]
