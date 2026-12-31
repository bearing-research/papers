# @name Read the digits
# @fetch digits_train https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz
# @fetch digits_train_labels https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz
# @fetch digits_test https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz
# @fetch digits_test_labels https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz
import gzip

import numpy as np
import pandas as pd


def numbers(path, header):
    return np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8, offset=header)


# Each picture is a row of 28 x 28 = 784 pixels. The paper learns from 55,000.
learn_x = numbers(digits_train, 16).reshape(-1, 784)[:55000]
learn_y = numbers(digits_train_labels, 8)[:55000].astype(int)
new_x = numbers(digits_test, 16).reshape(-1, 784)
new_y = numbers(digits_test_labels, 8).astype(int)
pd.DataFrame({"digits": ["to learn from", "new"], "pictures": [len(learn_y), len(new_y)]})
