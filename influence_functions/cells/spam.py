# @name Mail with some of its labels wrong
# @fetch mail_file https://huggingface.co/datasets/SetFit/enron_spam/resolve/1916f66c89d52221ae33eb57d44498b4f3a5df22/enron_spam_data.csv
# @timeout 3600
from scipy.special import expit
from sklearn.feature_extraction.text import CountVectorizer
from threadpoolctl import threadpool_limits

mail = pd.read_csv(mail_file).fillna("")
# Six people's mailboxes follow each other, each with its good mail first.
spam = (mail["Spam/Ham"] == "spam").to_numpy()
starts = [0, *np.flatnonzero(spam[:-1] & ~spam[1:]) + 1, len(mail)]


class Mail:
    """One mailbox, a fifth of it kept as new mail. A mail is how often it has each word."""

    def __init__(self, box, seed=0):
        some = slice(starts[box], starts[box + 1])
        order = np.random.default_rng(seed).permutation(starts[box + 1] - starts[box])
        cut = round(0.8 * len(order))
        texts = (mail["Subject"] + " " + mail["Message"])[some].to_numpy()[order]
        self.labels = np.where(spam[some], 1.0, -1.0)[order]
        words = CountVectorizer().fit(texts[:cut])
        self.size, self.counts = cut, words.transform(texts).astype(float)

    def learn(self, labels, decay):
        """Logistic regression: the weight of every word."""
        x = self.counts[: self.size]

        def loss(weights):
            margin = labels * (x @ weights)
            value = np.logaddexp(0, -margin).mean() + decay / 2 * weights @ weights
            slope = -(labels * expit(-margin)) @ x / self.size + decay * weights
            return value, slope

        options = {"maxiter": 5000, "maxcor": 20, "ftol": 1e-12, "gtol": 1e-8}
        start = np.zeros(x.shape[1])
        # With words this rare, several threads only wait for each other.
        with threadpool_limits(1):
            return minimize(loss, start, jac=True, method="L-BFGS-B", options=options).x

    def right(self, weights):
        """The share of new mail it tells right, in %."""
        said = self.counts[self.size :] @ weights
        return 100 * np.mean((said > 0) == (self.labels[self.size :] > 0))

    def pull(self, wrong, decay):
        """How hard each mail pulls on the fit, 0 to 1. With far more words than mails, the
        inverse Hessian is quicker to work out by mail."""
        root = np.sqrt(wrong * (1 - wrong))[:, None]
        mine = self.counts[: self.size].multiply(root).tocsr()
        table = (mine @ mine.T).toarray() + decay * self.size * np.eye(self.size)
        return 1 - decay * self.size * np.diag(np.linalg.inv(table))


def order_by(way, box, labels, weights, decay, seed):
    """Which mail to look at first."""
    margin = labels * (box.counts[: box.size] @ weights)
    if way == "at random":
        return np.random.default_rng(seed).permutation(box.size)
    if way == "loss":
        return np.argsort(margin)
    # A mail's influence on its own loss: the odds that its label is wrong, times its pull.
    return np.argsort(-np.exp(-margin) * box.pull(expit(-margin), decay))


def repair(box, decay, seed, checked=(0.1,), ways=("influence", "loss", "at random")):
    """Turn a tenth of the labels round, look at some of the mail, and put right what was wrong."""
    n = box.size
    turned = np.random.default_rng(seed).choice(n, n // 10, replace=False)
    labels = box.labels[:n].copy()
    labels[turned] *= -1
    weights = box.learn(labels, decay)
    rows = [{"way": "none", "checked, %": 0.0, "found, %": 0.0, "right, %": box.right(weights)}]
    for way in ways:
        order = order_by(way, box, labels, weights, decay, seed)
        for share in checked:
            some = order[: round(share * n)]
            better = labels.copy()
            better[some] = box.labels[some]
            rows.append(
                {
                    "way": way,
                    "checked, %": 100 * share,
                    "found, %": 100 * np.isin(turned, some).mean(),
                    "right, %": box.right(box.learn(better, decay)),
                }
            )
    return [row | {"decay": decay, "seed": seed} for row in rows]
