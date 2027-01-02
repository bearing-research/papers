# @name Three kinds of space
import numba as nb

BALL, FLAT, SHIFTED = 0, 1, 2
RIM = 1 - 1e-5


@nb.njit(nogil=True, fastmath=True)
def apart(kind, u, v, shift):
    """How far apart two places are. In the ball, a step near the rim is a long way. In flat space
    it is the square of the distance, as in the paper, with a shift for the third kind."""
    square = lu = lv = 0.0
    for k in range(len(u)):
        square += (u[k] - v[k] + shift[k]) ** 2
        lu += u[k] ** 2
        lv += v[k] ** 2
    if kind != BALL:
        return square
    return np.arccosh(1 + 2 * square / ((1 - lu) * (1 - lv)))


@nb.njit(nogil=True, fastmath=True)
def move(kind, place, slope, size, most):
    """One step down the slope, which near the rim is a short one, and back inside if it left."""
    length = 0.0
    for k in range(len(place)):
        length += place[k] ** 2
    if kind == BALL:
        size *= (1 - length) ** 2 / 4
    length = 0.0
    for k in range(len(place)):
        place[k] -= size * slope[k]
        length += place[k] ** 2
    if length >= most**2:
        place *= most / np.sqrt(length)


@nb.njit(nogil=True)
def is_above(ups, one):
    """Whether a meaning is among those above another, which are in order."""
    at = np.searchsorted(ups, one)
    return at < len(ups) and ups[at] == one


@nb.njit(nogil=True, fastmath=True)
def slopes_of(kind, u, others, places, shift, far, slopes, mine, on_shift):
    """For one noun and a true relative followed by strangers: how the loss, which is how little the
    true one stands out as the nearest, changes with every place."""
    size = len(u)
    lengths, bends = np.empty(len(others)), np.empty(len(others))
    lu = 0.0
    for k in range(size):
        lu += u[k] ** 2
    for n in range(len(others)):
        v = places[others[n]]
        square = lv = 0.0
        for k in range(size):
            square += (u[k] - v[k] + shift[k]) ** 2
            lv += v[k] ** 2
        far[n], lengths[n] = square, lv
        if kind == BALL:
            bends[n] = 1 + 2 * square / ((1 - lu) * (1 - lv))
            far[n] = np.log(bends[n] + np.sqrt(bends[n] ** 2 - 1))
    share = np.exp(far.min() - far)
    share /= share.sum()
    mine[:], on_shift[:] = 0, 0
    for n in range(len(others)):
        v = places[others[n]]
        grow = (n == 0) - share[n]
        if kind != BALL:
            for k in range(size):
                part = 2 * grow * (u[k] - v[k] + shift[k])
                mine[k] += part
                slopes[n, k] = -part
                on_shift[k] += part
            continue
        a, b = 1 - lu, 1 - lengths[n]
        # How the distance grows with a place: a part along the place itself and one toward the other.
        by = grow * 4 / (a * b * np.sqrt(max(bends[n] ** 2 - 1, 1e-15)))
        square = (bends[n] - 1) * a * b / 2
        for k in range(size):
            mine[k] += by * ((1 + square / a) * u[k] - v[k])
            slopes[n, k] = by * ((1 + square / b) * v[k] - u[k])


@nb.njit(nogil=True, fastmath=True)
def learn(kind, links, begins, size, rounds, unlike, most, slow, seed, places, shift):
    """Each noun is drawn to one above it and away from some it has nothing to do with. The first
    rounds are ten times slower, to find a good layout near the middle. In the last quarter the
    steps shrink to nothing."""
    np.random.seed(seed)
    many, factors = places.shape
    others, far = np.empty(unlike + 1, np.int64), np.empty(unlike + 1)
    slopes, mine, on_shift = np.empty((unlike + 1, factors)), np.empty(factors), np.empty(factors)
    for turn in range(rounds):
        pace = size / 10 if turn < slow else size * min(1, 4 * (1 - turn / rounds))
        for number in np.random.permutation(len(links)):
            low = links[number, 0]
            ups = links[begins[low] : begins[low + 1], 1]
            others[0] = links[number, 1]
            for n in range(1, unlike + 1):
                one = np.random.randint(many)
                while one == low or is_above(ups, one):
                    one = np.random.randint(many)
                others[n] = one
            slopes_of(kind, places[low], others, places, shift, far, slopes, mine, on_shift)
            move(kind, places[low], mine, pace, most)
            for n in range(unlike + 1):
                move(kind, places[others[n]], slopes[n], pace, most)
            if kind == SHIFTED:
                for k in range(factors):
                    shift[k] -= pace * on_shift[k]


@nb.njit(nogil=True, fastmath=True)
def judged(kind, places, shift, which, links, begins, asked, asked_begins):
    """For each of these nouns, all others in order of distance: how well those asked about come
    before the strangers (average precision), and at what place among strangers each comes. The
    rest of what is above the noun does not count."""
    scores, place_sum, counted = np.zeros(len(which)), 0.0, 0
    for at in range(len(which)):
        low = which[at]
        ups = links[begins[low] : begins[low + 1], 1]
        wanted = asked[asked_begins[low] : asked_begins[low + 1], 1]
        near = np.empty(len(wanted))
        for n in range(len(wanted)):
            near[n] = apart(kind, places[low], places[wanted[n]], shift)
        near.sort()
        before = np.zeros(len(wanted) + 1)
        nth = 0
        for one in range(len(places)):
            if nth < len(ups) and ups[nth] == one:
                nth += 1
            elif one != low:
                far = apart(kind, places[low], places[one], shift)
                if far < near[-1]:
                    before[np.searchsorted(near, far, side="right")] += 1
        total = 0.0
        for n in range(len(wanted)):
            total += before[n]
            scores[at] += (n + 1) / (n + 1 + total) / len(wanted)
            place_sum += total + 1
            counted += 1
    return scores.mean(), place_sum / counted


def starts_of(links, many):
    """Where the links of each noun begin. They are in order of the noun."""
    return np.r_[0, np.cumsum(np.bincount(links[:, 0], minlength=many))]


def embed(kind, links, many, size, factors, rounds, unlike=10, most=RIM, slow=10, seed=0):
    """Places for all nouns, from a tiny cloud around the middle."""
    places = np.random.default_rng(seed).uniform(-0.001, 0.001, (many, factors))
    shift = np.zeros(factors)
    learn(
        kind, links, starts_of(links, many), size, rounds, unlike, most, slow, seed, places, shift
    )
    return places, shift


def rebuilt(kind, links, begins, places, shift, which):
    """How well the places give back the links they were learned from."""
    return judged(kind, places, shift, which, links, begins, links, begins)
