# @name Read the digits
# @fetch digits_train https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz
# @fetch digits_train_labels https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz
import gzip

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits


def numbers(path, header):
    return np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8, offset=header)


pictures = (numbers(digits_train, 16).reshape(-1, 784) / 255).astype("f4")
answers = numbers(digits_train_labels, 8).astype(int)
mixed = np.random.default_rng(0).permutation(len(answers))
held, learned = mixed[:10000], mixed[10000:]
pd.DataFrame([{"to learn from": len(learned), "to choose on": len(held)}])
