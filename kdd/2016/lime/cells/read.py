# @name Read the reviews
# @fetch books_good https://huggingface.co/datasets/katossky/multi-domain-sentiment/resolve/b15129889c9667380958dad75185c1d22d46b262/books/positive.review
# @fetch books_bad https://huggingface.co/datasets/katossky/multi-domain-sentiment/resolve/b15129889c9667380958dad75185c1d22d46b262/books/negative.review
# @fetch dvds_good https://huggingface.co/datasets/katossky/multi-domain-sentiment/resolve/b15129889c9667380958dad75185c1d22d46b262/dvd/positive.review
# @fetch dvds_bad https://huggingface.co/datasets/katossky/multi-domain-sentiment/resolve/b15129889c9667380958dad75185c1d22d46b262/dvd/negative.review
# @fetch electronics_good https://huggingface.co/datasets/katossky/multi-domain-sentiment/resolve/b15129889c9667380958dad75185c1d22d46b262/electronics/positive.review
# @fetch electronics_bad https://huggingface.co/datasets/katossky/multi-domain-sentiment/resolve/b15129889c9667380958dad75185c1d22d46b262/electronics/negative.review
# @fetch kitchen_good https://huggingface.co/datasets/katossky/multi-domain-sentiment/resolve/b15129889c9667380958dad75185c1d22d46b262/kitchen/positive.review
# @fetch kitchen_bad https://huggingface.co/datasets/katossky/multi-domain-sentiment/resolve/b15129889c9667380958dad75185c1d22d46b262/kitchen/negative.review
import re

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer


def words_of(line):
    """A line lists words and pairs of words with their counts. Keep the single words."""
    return " ".join(w for w in re.findall(r"(\w*?):\d", line) if "_" not in w)


def read_reviews(good, bad, seed=1):
    """1,600 reviews to learn from and 400 to test on, half of each good, as 0/1 matrices."""
    rng = np.random.default_rng(seed)
    texts = [[words_of(line) for line in f.read_text("utf-8").splitlines()] for f in (good, bad)]
    texts = [[t[i] for i in rng.permutation(len(t))] for t in texts]
    old = texts[0][:800] + texts[1][:800]
    new = texts[0][800:] + texts[1][800:]
    counter = CountVectorizer(lowercase=False, binary=True, dtype=np.float32)
    x, x_new = counter.fit_transform(old), counter.transform(new)
    return {
        "x": x,
        "y": np.repeat([1, 0], 800),
        "x_new": x_new,
        "y_new": np.repeat([1, 0], [len(texts[0]) - 800, len(texts[1]) - 800]),
        "words": counter.get_feature_names_out(),
    }


reviews = {
    "books": read_reviews(books_good, books_bad),
    "DVDs": read_reviews(dvds_good, dvds_bad),
    "electronics": read_reviews(electronics_good, electronics_bad),
    "kitchen": read_reviews(kitchen_good, kitchen_bad),
}
pd.DataFrame(
    [
        {
            "reviews of": name,
            "to learn from": d["x"].shape[0],
            "to test on": d["x_new"].shape[0],
            "different words": len(d["words"]),
            "words in a review": d["x_new"].sum(axis=1).mean(),
        }
        for name, d in reviews.items()
    ]
).round(0)
