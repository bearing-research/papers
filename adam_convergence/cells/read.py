# @name Read the digits and the photos
# @fetch digits_train https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz
# @fetch digits_train_labels https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz
# @fetch digits_test https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz
# @fetch digits_test_labels https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz
# @fetch photos_train https://huggingface.co/datasets/uoft-cs/cifar10/resolve/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text/train-00000-of-00001.parquet
# @fetch photos_test https://huggingface.co/datasets/uoft-cs/cifar10/resolve/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text/test-00000-of-00001.parquet
import gzip
import io

import numpy as np
import pandas as pd
from PIL import Image


def numbers(path, header):
    return np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8, offset=header)


def read_digits(images, labels):
    """Each digit is a row of 784 pixels from 0 to 1."""
    return (numbers(images, 16).reshape(-1, 784) / 255).astype("f4"), numbers(labels, 8).astype(int)


def read_photos(path):
    table = pd.read_parquet(path)
    photos = np.stack([np.asarray(Image.open(io.BytesIO(p["bytes"]))) for p in table["img"]])
    return photos.astype("f4") / 64 - 2, table["label"].to_numpy()


pictures = {
    "digits": {
        "learn": read_digits(digits_train, digits_train_labels),
        "test": read_digits(digits_test, digits_test_labels),
    },
    "photos": {"learn": read_photos(photos_train), "test": read_photos(photos_test)},
}
pd.DataFrame(
    [
        {"pictures": name, "to learn from": len(d["learn"][1]), "to test on": len(d["test"][1])}
        for name, d in pictures.items()
    ]
)
