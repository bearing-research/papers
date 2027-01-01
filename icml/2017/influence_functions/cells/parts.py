# @name Which parts of the formula matter?
from scipy.special import expit


class Two:
    """Tell two kinds apart, `y` being -1 or 1, with logistic regression."""

    def __init__(self, x, y, decay=DECAY):
        self.x, self.y, self.decay = x, y, decay
        self.weights = np.zeros(x.shape[1])
        for _ in range(100):
            self.wrong = expit(-y * (x @ self.weights))  # the chance of the wrong answer
            slope = -(x.T @ (y * self.wrong)) / len(y) + self.decay * self.weights
            much = self.wrong * (1 - self.wrong)
            hessian = (x * much[:, None]).T @ x / len(y) + self.decay * np.eye(x.shape[1])
            if abs(slope).max() < 1e-13:
                break
            self.weights = self.weights - np.linalg.solve(hessian, slope)
        self.hessian = hessian

    def without_each(self, together=500):
        """The weights learned without the first picture, without the second, and so on."""
        inverse, out = np.linalg.inv(self.hessian), []
        for at in range(0, len(self.y), together):
            some = np.arange(at, min(at + together, len(self.y)))
            stack = np.repeat(self.weights[:, None], len(some), axis=1)
            for _ in range(50):
                wrong = self.y[:, None] * expit(-self.y[:, None] * (self.x @ stack))
                wrong[some, np.arange(len(some))] = 0
                slopes = -(self.x.T @ wrong) / len(self.y) + self.decay * stack
                if abs(slopes).max() < 1e-9:
                    break
                stack = stack - inverse @ slopes
            out.append(stack)
        return np.concatenate(out, axis=1)


def ones_and_sevens(pictures, answers):
    some = np.isin(answers, (1, 7))
    return pictures[some], np.where(answers[some] == 7, 1.0, -1.0)


pair_x, pair_y = ones_and_sevens(x, learn_y)
pair_new_x, pair_new_y = ones_and_sevens(x_new, new_y)
pair = Two(pair_x, pair_y)
pair_again = pair.without_each()
WAYS = {
    "all of it": (True, True),
    "without the loss": (False, True),
    "without the Hessian": (True, False),
    "closeness alone": (False, False),
}
parts = []
for new in np.random.default_rng(0).choice(len(pair_new_y), 20, replace=False):
    a, b = pair_new_x[new], pair_new_y[new]
    off = expit(-b * (a @ pair.weights))
    actual = np.logaddexp(0, -b * (a @ pair_again)) - np.logaddexp(0, -b * (a @ pair.weights))
    for way, (with_loss, with_hessian) in WAYS.items():
        direction = np.linalg.solve(pair.hessian, a) if with_hessian else a
        said = b * pair_y * off * (pair_x @ direction) * (pair.wrong if with_loss else 1)
        parts.append({"new digit": new, "formula": way, "r": np.corrcoef(said, actual)[0, 1]})
parts = pd.DataFrame(parts)
parts.groupby("formula", sort=False)["r"].agg(["mean", "min", "max"]).reset_index().round(3)
