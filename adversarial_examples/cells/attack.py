# @name The attack
EPS = 0.25


def fast_sign(network, pictures, answers, eps=EPS):
    """The fast gradient sign method: every pixel moves by *eps*, up or down, whichever way
    makes the loss larger."""
    score, seen = scores(network, pictures)
    _, slope = slopes(network, seen, miss(score, answers))
    return pictures + np.float32(eps) * np.sign(slope)


def judge(chance, answers):
    """Percent answered wrong, and how sure the network is of its wrong answers, in percent."""
    wrong = chance.argmax(axis=1) != answers
    sure = chance.max(axis=1)[wrong].mean() if wrong.any() else np.nan
    return float(wrong.mean() * 100), float(sure * 100)


def fooled(network, pictures, answers):
    return judge(chances(scores(network, pictures)[0]), answers)
