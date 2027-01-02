# @name The earlier ways: products of factors
# @timeout 3600

import numba as nb


@nb.njit(nogil=True)
def draw_unseen(person, known):
    while True:
        film = np.random.randint(known.shape[1])
        if not known[person, film]:
            return film


@nb.njit(nogil=True, fastmath=True)
def dot(a, b):
    total = np.float32(0)
    for k in range(len(a)):
        total += a[k] * b[k]
    return total


@nb.njit(nogil=True)
def start(seed, people, films, factors, spread):
    np.random.seed(seed)
    draw = lambda many: np.random.normal(0, spread, (many, factors)).astype(np.float32)
    return draw(people), draw(films)


@nb.njit(nogil=True, fastmath=True)
def one_pass(mine, theirs, lean, tilt, seen, known, size, hold, unseen):
    """Steps on one example at a time. With `unseen` films to each film seen, a yes-or-no loss on
    each of them. With none, BPR: the film seen has to score above one unseen."""
    size, hold = np.float32(size), np.float32(hold)
    for at in np.random.permutation(len(seen)):
        person, film = seen[at]
        p = mine[person]
        if unseen == 0:
            other = draw_unseen(person, known)
            a, b = theirs[film], theirs[other]
            lead = tilt[film] - tilt[other] + dot(p, a) - dot(p, b)
            push = np.float32(1 / (1 + np.exp(lead)))
            for k in range(len(p)):
                was = p[k]
                p[k] += size * (push * (a[k] - b[k]) - hold * was)
                a[k] += size * (push * was - hold * a[k])
                b[k] += size * (-push * was - hold * b[k])
            tilt[film] += size * (push - hold * tilt[film])
            tilt[other] += size * (-push - hold * tilt[other])
        for turn in range(unseen + 1 if unseen else 0):
            one = film if turn == 0 else np.random.randint(len(theirs))
            q = theirs[one]
            score = dot(p, q) + lean[person] + tilt[one] + tilt[-1]
            push = np.float32((turn == 0) - 1 / (1 + np.exp(-score)))
            for k in range(len(p)):
                was = p[k]
                p[k] += size * (push * q[k] - hold * was)
                q[k] += size * (push * was - hold * q[k])
            tilt[one] += size * (push - hold * tilt[one])
            lean[person] += size * (push - hold * lean[person])
            tilt[-1] += size * (push - hold * tilt[-1])


@nb.njit(nogil=True, fastmath=True)
def solve_side(mine, theirs, begins, others, weights_mine, weights_theirs, hold):
    """eALS: each factor in turn is set to what fits best, with every pair never seen counted as a
    no, in bulk. The more popular a film, the more a no to it counts."""
    factors = mine.shape[1]
    bulk = np.zeros((factors, factors), np.float32)
    for j in range(len(theirs)):
        for a in range(factors):
            by = weights_theirs[j] * theirs[j, a]
            for b in range(factors):
                bulk[a, b] += by * theirs[j, b]
    for i in range(len(mine)):
        near = others[begins[i] : begins[i + 1]]
        scores = np.empty(len(near), np.float32)
        for n, j in enumerate(near):
            scores[n] = dot(mine[i], theirs[j])
        for f in range(factors):
            top = below = np.float32(0)
            was = mine[i, f]
            for n, j in enumerate(near):
                q = theirs[j, f]
                less = 1 - weights_mine[i] * weights_theirs[j]
                top += (1 - less * (scores[n] - was * q)) * q
                below += less * q * q
            rest = dot(mine[i], bulk[f]) - was * bulk[f, f]
            top -= weights_mine[i] * rest
            below += weights_mine[i] * bulk[f, f] + hold
            mine[i, f] = top / below
            for n, j in enumerate(near):
                scores[n] += (mine[i, f] - was) * theirs[j, f]


def grouped(key, value, many):
    """The values of each key, one after the other, and where each key's begin."""
    order = np.argsort(key, kind="stable")
    return np.r_[0, np.cumsum(np.bincount(key, minlength=many))], value[order]


FROM_PEOPLE = grouped(seen[:, 0], seen[:, 1], people)
FROM_FILMS = grouped(seen[:, 1], seen[:, 0], films)


def best_of(passes, patience=5, every=1):
    """Goes on until the films held back have not been ranked better for a while. What counts is
    the pass that ranked those best."""
    best, waited = (-1.0, None, 0), 0
    for number, state in enumerate(passes, 1):
        if number % every:
            continue
        hits, gain = judge(by_factors(*state, to_choose))
        if hits + gain > best[0]:
            best, waited = (hits + gain, judge(by_factors(*state, to_rank)), number), 0
            kept = [x.copy() for x in state]
        elif (waited := waited + 1) >= patience:
            break
    return *best, kept


def steps(factors, size, hold, unseen, most, seed=0):
    mine, theirs = start(seed, people, films, factors, 0.1)
    lean, tilt = np.zeros(people, np.float32), np.zeros(films + 1, np.float32)
    for _ in range(most):
        one_pass(mine, theirs, lean, tilt, seen, known, size, hold, unseen)
        yield mine, theirs, tilt


def solved(factors, nos, tilted, hold, most, seed=0):
    mine, theirs = start(seed, people, films, factors, 0.01)
    weights = popular**tilted
    weights = (nos * weights / weights.sum()).astype(np.float32)
    flat = np.ones(people, np.float32)
    for _ in range(most):
        solve_side(mine, theirs, *FROM_PEOPLE, flat, weights, np.float32(hold))
        solve_side(theirs, mine, *FROM_FILMS, weights, flat, np.float32(hold))
        yield mine, theirs, np.zeros(films, np.float32)
