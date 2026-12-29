# @name Read the photos and the digits
# @fetch photos_train https://huggingface.co/datasets/uoft-cs/cifar10/resolve/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text/train-00000-of-00001.parquet
# @fetch photos_test https://huggingface.co/datasets/uoft-cs/cifar10/resolve/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text/test-00000-of-00001.parquet
# @fetch digits_train https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz
# @fetch digits_train_labels https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz
# @fetch digits_test https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz
# @fetch digits_test_labels https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz
import gzip
import io

import numpy as np
import pandas as pd
from PIL import Image


def read_photos(path):
    """Each photo's middle 28 x 28 pixels, in 3 colors, as one row, and what it shows, 0 to 9."""
    table = pd.read_parquet(path)
    photos = np.stack([np.asarray(Image.open(io.BytesIO(p["bytes"]))) for p in table["img"]])
    return photos[:, 2:30, 2:30].reshape(len(photos), -1), table["label"].to_numpy()


def numbers(path, header):
    return np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8, offset=header)


def read_digits(images, labels):
    return numbers(images, 16).reshape(-1, 784), numbers(labels, 8).astype(int)


photos = {"train": read_photos(photos_train), "test": read_photos(photos_test)}
digits = {
    "train": read_digits(digits_train, digits_train_labels),
    "test": read_digits(digits_test, digits_test_labels),
}
pd.DataFrame(
    [
        {
            "pictures": name,
            "to learn from": len(d["train"][1]),
            "to test on": len(d["test"][1]),
            "numbers in each": d["train"][0].shape[1],
        }
        for name, d in (("photos (CIFAR-10)", photos), ("digits (MNIST)", digits))
    ]
)
