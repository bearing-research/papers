# @name Every setting of a simple model that reads digits
# @timeout 7200
from time import thread_time

RATES = np.geomspace(1e-4, 1, 10)
PENALTIES = (0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
BATCHES = (20, 50, 120, 300, 800, 2000)
PASSES = (5, 10, 20, 35, 60, 100)


def learn_digits(rate, penalty, batch):
    """Logistic regression by plain steps down the slope. Gives the share of the held digits that
    is wrong after so many passes over the others, and the processor's seconds it took to get there."""
    with threadpool_limits(1):
        x, y = pictures[learned], np.eye(10, dtype="f4")[answers[learned]]
        new, true = pictures[held], answers[held]
        weights, shift = np.zeros((784, 10), "f4"), np.zeros(10, "f4")
        draw = np.random.default_rng(0)
        wrong, seconds, spent = [], [], 0.0
        for done in range(1, PASSES[-1] + 1):
            began = thread_time()
            order = draw.permutation(len(x))
            for start in range(0, len(x), batch):
                some = order[start : start + batch]
                one = x[some]
                scores = one @ weights + shift
                share = np.exp(scores - scores.max(axis=1, keepdims=True))
                share /= share.sum(axis=1, keepdims=True)
                off = (share - y[some]) * np.float32(rate / len(some))
                weights *= np.float32(1 - min(1, rate * penalty))
                weights -= one.T @ off
                shift -= off.sum(axis=0)
            spent += thread_time() - began
            if done in PASSES:
                wrong.append(float(((new @ weights + shift).argmax(axis=1) != true).mean()))
                seconds.append(spent)
    return wrong, seconds


settings = [(r, p, b) for r in RATES for p in PENALTIES for b in BATCHES]
learned_all = Parallel(4)(delayed(learn_digits)(*one) for one in settings)
SIZES = (len(RATES), len(PENALTIES), len(BATCHES), len(PASSES))
wrong = np.array([w for w, _ in learned_all]).reshape(SIZES)
seconds = np.array([s for _, s in learned_all]).reshape(SIZES)
at = np.unravel_index(wrong.argmin(), SIZES)
pd.DataFrame(
    [
        {
            "settings": wrong.size,
            "lowest error": wrong.min(),
            "its rate": RATES[at[0]],
            "its penalty": PENALTIES[at[1]],
            "its batch": BATCHES[at[2]],
            "its passes": PASSES[at[3]],
            "middle error": np.median(wrong),
            "hours for all": seconds[..., -1].sum() / 3600,
        }
    ]
)
