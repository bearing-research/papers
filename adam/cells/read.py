# @name Read the digits and the film reviews
# @fetch digits_train https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz
# @fetch digits_train_labels https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz
# @fetch digits_test https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz
# @fetch digits_test_labels https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz
# @fetch reviews_train https://huggingface.co/datasets/stanfordnlp/imdb/resolve/e6281661ce1c48d982bc483cf8a173c1bbeb5d31/plain_text/train-00000-of-00001.parquet
# @fetch reviews_test https://huggingface.co/datasets/stanfordnlp/imdb/resolve/e6281661ce1c48d982bc483cf8a173c1bbeb5d31/plain_text/test-00000-of-00001.parquet
import gzip
import re
from collections import Counter

import pandas as pd
from scipy import sparse


def numbers(path, header):
    return np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8, offset=header)


def read_digits(images, labels):
    pictures = numbers(images, 16).reshape(-1, 784).astype(np.float32) / 255
    return pictures, numbers(labels, 8).astype(int)


def words_of(texts):
    return [set(re.findall(r"[a-z0-9']+", t.lower().replace("<br />", " "))) for t in texts]


def mark_words(reviews, place):
    """A row a review and a column a word: 1 where the review has the word."""
    rows = [sorted(place[w] for w in words if w in place) for words in reviews]
    starts = np.cumsum([0] + [len(r) for r in rows])
    columns = np.concatenate(rows).astype(np.int32)
    ones = np.ones(len(columns), np.float32)
    return sparse.csr_matrix((ones, columns, starts), shape=(len(rows), len(place)))


tables = [pd.read_parquet(path) for path in (reviews_train, reviews_test)]
words = [words_of(t["text"]) for t in tables]
# The 10,000 words that the most training reviews have, ties by the alphabet.
counts = Counter(w for review in words[0] for w in review)
counted = sorted(counts.items(), key=lambda c: (-c[1], c[0]))
place = {w: i for i, (w, _) in enumerate(counted[:10_000])}
digits = [
    read_digits(digits_train, digits_train_labels),
    read_digits(digits_test, digits_test_labels),
]
reviews = [
    (mark_words(w, place), t["label"].to_numpy()) for w, t in zip(words, tables, strict=True)
]
pd.DataFrame(
    [
        {
            "data": name,
            "to learn from": x.shape[0],
            "to test on": test[0].shape[0],
            "numbers in each": x.shape[1],
            "not zero, %": 100 * (x != 0).mean(),
        }
        for name, ((x, _), test) in (("digits (MNIST)", digits), ("film reviews (IMDB)", reviews))
    ]
).round(1)
