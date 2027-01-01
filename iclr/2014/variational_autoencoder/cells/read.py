# @name Read the digits
# @fetch digits_train https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz
# @fetch digits_test https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz
# @fetch digits_test_labels https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz
import gzip

import numpy as np
import pandas as pd


def pictures(path, seed):
    """Every pixel is ink or no ink, drawn once with its grey as the chance of ink. So the model
    gives a true probability to exactly what it sees."""
    grey = np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8, offset=16).reshape(-1, 784)
    drawn = np.random.default_rng(seed).random(grey.shape, np.float32) * 255 < grey
    return drawn.astype(np.float32)


def kinds(path):
    return np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8, offset=8).astype(int)


# The paper learns from 50,000 and does not use the answers. They only color a figure.
learn_x, new_x = pictures(digits_train, 0)[:50000], pictures(digits_test, 1)
new_kind = kinds(digits_test_labels)
pd.DataFrame({"digits": ["to learn from", "new"], "pictures": [len(learn_x), len(new_x)]})
