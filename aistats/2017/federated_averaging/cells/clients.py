# @name A hundred clients
# @fetch digits_train https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz
# @fetch digits_train_labels https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz
# @fetch digits_test https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz
# @fetch digits_test_labels https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz
import gzip

import numpy as np
import pandas as pd

CLIENTS, EACH = 100, 600


def read(images, labels):
    """Pictures of 28 by 28 points, from 0, black, to 1."""
    points, names = (
        np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8, offset=header)
        for path, header in ((images, 16), (labels, 8))
    )
    return (points.reshape(-1, 784) / 255).astype(np.float32), names.astype(np.int64)


digits, names = read(digits_train, digits_train_labels)
test_digits, test_names = read(digits_test, digits_test_labels)


def dealt(how, seed=0):
    """Which digits each client holds. Mixed: any. Split: two runs of 300 from the digits in order,
    so that most clients know two digits only."""
    rng = np.random.default_rng(seed)
    if how == "mixed":
        return rng.permutation(len(digits)).reshape(CLIENTS, EACH)
    in_order = np.argsort(names, kind="stable").reshape(2 * CLIENTS, EACH // 2)
    return in_order[rng.permutation(2 * CLIENTS)].reshape(CLIENTS, EACH)


holds = {how: dealt(how) for how in ("mixed", "split")}
pd.DataFrame(
    [
        {"digits are": how, "different digits a client has": n, "clients": int(count)}
        for how, held in holds.items()
        for n, count in zip(
            *np.unique([len(np.unique(names[one])) for one in held], return_counts=True),
            strict=True,
        )
    ]
)
