# @name Training, with or without the attack
import os

from joblib import Parallel, delayed, parallel_config

EPOCHS = 20  # How often each picture is seen.
BATCH, RATE = 200, 0.002


def ink(pictures):
    """Pixels from 0, no ink, to 1, full ink."""
    return pictures.astype("f4") / 255


class Adam:
    """Adam for one table of weights: each weight moves by its recent average slope over that
    slope's usual size."""

    def __init__(self, like):
        self.mean, self.square, self.move = (np.zeros_like(like) for _ in range(3))
        self.step = 0

    def __call__(self, weight, slope, rate):
        self.step += 1
        np.multiply(slope, np.float32(0.1), out=self.move)
        self.mean *= np.float32(0.9)
        self.mean += self.move
        self.square *= np.float32(0.999)
        slope *= slope
        slope *= np.float32(0.001)
        self.square += slope
        np.sqrt(self.square, out=self.move)
        self.move += np.float32(1e-8)
        np.divide(self.mean, self.move, out=self.move)
        self.move *= np.float32(rate * (1 - 0.999**self.step) ** 0.5 / (1 - 0.9**self.step))
        weight -= self.move


def train(units, pictures, answers, seed, extra=None, eps=EPS, epochs=EPOCHS, decay=0.0):
    """Train on 200 pictures at a time, with a rate that falls to 0. *extra* is what the network
    sees besides the pictures: "attack" adds each picture attacked, with half of the loss, and
    "signs" or "uniform" puts noise as large as the attack on the pictures."""
    draw = np.random.default_rng(seed + 1000)
    network = new_network(units, seed, pictures.shape[1])
    rules = [[Adam(part) for part in layer] for layer in network]
    steps = epochs * (len(answers) // BATCH)
    done = 0
    while done < steps:
        order = draw.permutation(len(answers))
        for at in range(0, len(order) - BATCH + 1, BATCH):
            chosen = order[at : at + BATCH]
            x, y = ink(pictures[chosen]), answers[chosen]
            if extra == "signs":
                x += np.float32(eps) * draw.choice(np.array([-1, 1], "f4"), x.shape)
            elif extra == "uniform":
                x += np.float32(2 * eps) * (draw.random(x.shape, "f4") - np.float32(0.5))
            score, seen = scores(network, x, draw)
            found, slope = slopes(network, seen, miss(score, y) / BATCH, extra == "attack")
            if extra == "attack":
                score, seen = scores(network, x + np.float32(eps) * np.sign(slope), draw)
                again, _ = slopes(network, seen, miss(score, y) / BATCH, False)
                found = [
                    [(a + b) / 2 for a, b in zip(*layers, strict=True)]
                    for layers in zip(found, again, strict=True)
                ]
            if decay:
                found[0][0][...] += np.float32(decay) * np.sign(network[0][0])
            rate = RATE * (1 - done / steps)
            for layer, layer_rules, change in zip(network, rules, found, strict=True):
                for part, rule, slope in zip(layer, layer_rules, change, strict=True):
                    rule(part, slope, rate)
            done += 1
    return network


def side_by_side(function, jobs):
    """Run the jobs on every core, one thread each."""
    with parallel_config(backend="loky", inner_max_num_threads=1):
        return Parallel(n_jobs=os.cpu_count())(delayed(function)(*job) for job in jobs)
