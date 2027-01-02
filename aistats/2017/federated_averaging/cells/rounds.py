# @name Rounds of averaging
from itertools import count

TARGET = 0.97


def rounds_of(how, taking, passes, batch, size, seed=0, push=0.0):
    """One network after the other, as the server holds them. With a push, the server goes on a
    little in the direction of the rounds before."""
    rng = np.random.default_rng(seed)
    net, going = fresh(seed), np.zeros(len(fresh(seed)), np.float32)
    for _ in count():
        who = rng.choice(CLIENTS, taking, replace=False)
        orders = np.stack([[rng.permutation(holds[how][c]) for _ in range(passes)] for c in who])
        average = at_clients(net, digits, names, orders, batch, size)
        going = np.float32(push) * going + (average - net)
        net = net + going
        yield net


def curve(limit, *settings, until=1.0, **more):
    """The share of test digits read right after each round, until it is enough or the limit."""
    shares = []
    for net in rounds_of(*settings, **more):
        shares.append(judged(net, test_digits, test_names)[1])
        if shares[-1] >= until or len(shares) >= limit:
            return np.array(shares)


def reached(shares, target=TARGET):
    """The round at which the best share so far crosses the target, in between two rounds."""
    best = np.maximum.accumulate(shares)
    if best[-1] < target:
        return np.inf
    after = int((best >= target).argmax())
    before = best[after - 1] if after else 0.0
    return after + (target - before) / (best[after] - before)


SIZES_TRIED = tuple(round(10 ** (n / 3 - 2), 3) for n in range(8))  # 0.01, 0.022, ... 2.154


def quickest(limit, how, taking, passes, batch, first, **more):
    """From a first size of step, tries the next larger and smaller ones for as long as they reach
    the target in fewer rounds. Gives the rounds, and the size that took them."""
    found = {}

    def tried(at):
        if at not in found and 0 <= at < len(SIZES_TRIED):
            most = min([limit, *(int(np.ceil(r)) for r in found.values() if np.isfinite(r))])
            shares = curve(most, how, taking, passes, batch, SIZES_TRIED[at], until=TARGET, **more)
            found[at] = reached(shares)
        return found.get(at, np.inf)

    best = SIZES_TRIED.index(first)
    tried(best)
    for way in (1, -1):
        while tried(best + way) < found[best]:
            best += way
    return found[best], SIZES_TRIED[best]
