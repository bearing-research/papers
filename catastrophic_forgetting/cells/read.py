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


def read_pictures(images, labels):
    """Each picture as a row of 28 x 28 = 784 pixels, and what it shows, 0 to 9."""
    return numbers(images, 16).reshape(-1, 784), numbers(labels, 8)


digits = {
    "train": read_pictures(digits_train, digits_train_labels),
    "test": read_pictures(digits_test, digits_test_labels),
}
clothes = {
    "train": read_pictures(clothes_train, clothes_train_labels),
    "test": read_pictures(clothes_test, clothes_test_labels),
}
pd.DataFrame(
    [
        {"pictures": name, "to learn from": len(d["train"][1]), "to test on": len(d["test"][1])}
        for name, d in (("digits (MNIST)", digits), ("clothes (Fashion-MNIST)", clothes))
    ]
)
