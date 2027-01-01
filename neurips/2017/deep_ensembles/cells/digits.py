# @name Digits, letters and clothes
# @fetch digits_train https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz
# @fetch digits_train_labels https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz
# @fetch digits_test https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz
# @fetch digits_test_labels https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz
# @fetch clothes_train https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/train-images-idx3-ubyte.gz
# @fetch clothes_train_labels https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/train-labels-idx1-ubyte.gz
# @fetch clothes_test https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/t10k-images-idx3-ubyte.gz
# @fetch clothes_test_labels https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/t10k-labels-idx1-ubyte.gz
# @fetch letters_test https://huggingface.co/datasets/tanganke/emnist_letters/resolve/4236c26fe034bc5b23851adc00067fa87b8ac16b/emnist-letters/test-00000-of-00001.parquet
import gzip
from io import BytesIO

import pyarrow.parquet as pq
from PIL import Image


def pictures(file):
    raw = gzip.decompress(file.read_bytes())
    return np.frombuffer(raw, np.uint8, offset=16).reshape(-1, 784).astype(np.float32) / 255


def labels(file):
    return np.frombuffer(gzip.decompress(file.read_bytes()), np.uint8, offset=8).astype(np.int32)


digits = pictures(digits_train), labels(digits_train_labels)
new_digits = pictures(digits_test), labels(digits_test_labels)
clothes = pictures(clothes_train), labels(clothes_train_labels)
new_clothes = pictures(clothes_test), labels(clothes_test_labels)
rows = pq.read_table(letters_test).to_pydict()["image"]
letters = np.stack([np.asarray(Image.open(BytesIO(row["bytes"]))).ravel() for row in rows])
letters = letters[np.random.default_rng(0).permutation(len(letters))[:10000]] / np.float32(255)
