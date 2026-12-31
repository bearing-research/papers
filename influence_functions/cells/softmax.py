# @name A softmax classifier, and what each picture did to it
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

DECAY = 0.01  # the paper's L2


def chances(scores):
    out = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return out / out.sum(axis=-1, keepdims=True)


def loss_of(weights, x, y):
    """The loss on each picture. `weights` has a row for each pixel and a column for each digit."""
    scores = x @ weights
    scores -= scores.max(axis=1, keepdims=True)
    return np.log(np.exp(scores).sum(axis=1)) - scores[np.arange(len(y)), y]


class Softmax:
    """Learn from pictures `x` with answers `y`, down to the very bottom of the loss. The paper's
    formulas hold only there."""

    def __init__(self, x, y, kinds=10):
        self.x, self.y, self.right = x, y, np.eye(kinds)[y]
        shape = (x.shape[1], kinds)

        def loss_and_slope(flat):
            weights = flat.reshape(shape)
            loss = loss_of(weights, x, y).mean() + DECAY / 2 * (weights**2).sum()
            return loss, self.slope(weights).ravel()

        start = minimize(loss_and_slope, np.zeros(shape).ravel(), jac=True, method="L-BFGS-B")
        self.weights = start.x.reshape(shape)
        for _ in range(50):
            self.factor = cho_factor(self.hessian(), check_finite=False)
            slope = self.slope(self.weights)
            if abs(slope).max() < 1e-11 * abs(x).max():
                break
            step = self.solve(slope).ravel()
            before = loss_and_slope(self.weights.ravel())[0]
            while loss_and_slope(self.weights.ravel() - step)[0] > before + 1e-12:
                step = step / 2
            self.weights = self.weights - step.reshape(shape)
        else:
            raise ValueError("it did not get to the bottom; try columns of about the same size")
        self.chance = chances(x @ self.weights)

    def slope(self, weights):
        off = chances(self.x @ weights) - self.right
        return self.x.T @ off / len(self.x) + DECAY * weights

    def hessian(self):
        """How the slope changes with every weight: 7,840 rows and as many columns."""
        chance, (pixels, kinds) = chances(self.x @ self.weights), self.weights.shape
        out = np.empty((kinds, pixels, kinds, pixels))
        for a in range(kinds):
            for b in range(a, kinds):
                much = chance[:, a] * ((a == b) - chance[:, b])
                out[a, :, b] = (self.x * much[:, None]).T @ self.x / len(self.x)
                out[b, :, a] = out[a, :, b].T
        out = out.reshape(pixels * kinds, -1)
        out[np.diag_indices(len(out))] += DECAY
        return out

    def solve(self, slopes):
        """The Hessian's inverse times one slope, or times a stack of them."""
        turned = np.moveaxis(slopes, -1, -2)
        flat = turned.reshape(-1, self.weights.size).T
        solved = cho_solve(self.factor, flat, check_finite=False).T.reshape(turned.shape)
        return np.moveaxis(solved, -1, -2)

    def slope_at(self, x, y):
        """The slope of the loss on a single picture."""
        off = chances(x @ self.weights)
        off[y] -= 1
        return np.outer(x, off)

    def predicted(self, direction):
        """How the loss on a new picture should change when each picture learned from is taken
        out. `direction` is the inverse Hessian times the slope of that loss."""
        own = ((self.x @ direction) * (self.chance - self.right)).sum(axis=1)
        # As in the paper, each picture carries its share of the weight decay with it.
        return (own + DECAY * (self.weights * direction).sum()) / len(self.x)

    def without(self, groups, together=25):
        """Learn again without each group of pictures, to the bottom. One set of weights each."""
        out = []
        for at in range(0, len(groups), together):
            some = groups[at : at + together]
            stack = np.repeat(self.weights[None], len(some), axis=0)
            # The mean is over the pictures that are left. Times their share, here on both sides.
            left = 1 - np.array([len(group) for group in some])[:, None, None] / len(self.x)
            for _ in range(200):
                scores = self.x @ np.concatenate(stack, axis=1)
                off = chances(scores.reshape(len(self.x), len(some), -1)) - self.right[:, None]
                for n, group in enumerate(some):
                    off[group, n] = 0
                slopes = (self.x.T @ off.reshape(len(self.x), -1)) / len(self.x)
                slopes = slopes.reshape(len(slopes), len(some), -1).swapaxes(0, 1)
                slopes += DECAY * left * stack
                if abs(slopes).max() < 1e-9:
                    break
                stack = stack - self.solve(slopes)
            else:
                raise ValueError("it did not get to the bottom")
            out += list(stack)
        return out
