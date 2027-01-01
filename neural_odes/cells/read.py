# @name Read the digits
# @fetch digits_train https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz
# @fetch digits_train_labels https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz
# @fetch digits_test https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz
# @fetch digits_test_labels https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz
import gzip


def numbers(path, header):
    return np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8, offset=header)


def read_digits(images, labels):
    """Pictures of 28 by 28 pixels, from 0, black, to 1."""
    pictures = (numbers(images, 16).reshape(-1, 28, 28, 1) / 255).astype("f4")
    return pictures, numbers(labels, 8).astype(int)


digits = {
    "learn": read_digits(digits_train, digits_train_labels),
    "test": read_digits(digits_test, digits_test_labels),
}
pd.DataFrame([{"part": part, "digits": len(y)} for part, (_, y) in digits.items()])
