# @name The digits
# @fetch digits_train https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz
# @fetch digits_train_labels https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz
# @fetch digits_test https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz
# @fetch digits_test_labels https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz
import gzip


def unpack(file, offset, shape):
    raw = np.frombuffer(gzip.decompress(file.read_bytes()), np.uint8, offset=offset)
    return raw.reshape(shape)


pictures = unpack(digits_train, 16, (-1, 784)).astype(np.float32) / 255
kinds = unpack(digits_train_labels, 8, -1).astype(np.int32)
new_pictures = unpack(digits_test, 16, (-1, 784)).astype(np.float32) / 255
new_kinds = unpack(digits_test_labels, 8, -1).astype(np.int32)
# The last 10,000 are held back, to choose the width of the score's windows.
learned, held = pictures[:50000], pictures[50000:]
