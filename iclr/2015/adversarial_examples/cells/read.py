# @name Read the digits, and pictures of clothes
# @fetch digits_train https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz
# @fetch digits_train_labels https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz
# @fetch digits_test https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz
# @fetch digits_test_labels https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz
# @fetch clothes_train https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/train-images-idx3-ubyte.gz
# @fetch clothes_train_labels https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/train-labels-idx1-ubyte.gz
# @fetch clothes_test https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/t10k-images-idx3-ubyte.gz
# @fetch clothes_test_labels https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/t10k-labels-idx1-ubyte.gz
import gzip

import numpy as np
import pandas as pd


def numbers(path, header):
    return np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8, offset=header)


def in_parts(train, train_labels, test, test_labels):
    """Each picture is a row of 28 x 28 = 784 pixels. As in the paper, 5,000 of the pictures to
    learn from are set aside to check on."""
    pictures, answers = numbers(train, 16).reshape(-1, 784), numbers(train_labels, 8)
    order = np.random.default_rng(0).permutation(len(answers))
    check, learn = order[:5000], order[5000:]
    return {
        "train": (pictures[learn], answers[learn]),
        "check": (pictures[check], answers[check]),
        "test": (numbers(test, 16).reshape(-1, 784), numbers(test_labels, 8)),
    }


pictures = {
    "digits": in_parts(digits_train, digits_train_labels, digits_test, digits_test_labels),
    "clothes": in_parts(clothes_train, clothes_train_labels, clothes_test, clothes_test_labels),
}
pd.DataFrame(
    [
        {"pictures of": name, **{f"to {part}": len(d[part][1]) for part in d}}
        for name, d in pictures.items()
    ]
).rename(columns={"to train": "to learn from", "to check": "to check on", "to test": "to test on"})
