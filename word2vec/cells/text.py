# @name Twenty million words of Wikipedia
# @fetch articles https://huggingface.co/datasets/wikimedia/wikipedia/resolve/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.en/train-00000-of-00041.parquet
# @timeout 3600
import re
from typing import NamedTuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

WORDS = 20_000_000  # how many to learn from
RARE = 5  # words seen fewer times are dropped, as in the paper
SENTENCES = re.compile(r"[.!?\n]+")
TOKENS = re.compile(r"[a-z]+")


def sentences(file, limit):
    """The words of each sentence, in lower case, without numbers and signs."""
    seen = 0
    for batch in pq.ParquetFile(file).iter_batches(256, columns=["text"]):
        for text in batch.column(0).to_pylist():
            for sentence in SENTENCES.split(text.lower()):
                some = TOKENS.findall(sentence)
                if len(some) > 2:
                    yield some
                    seen += len(some)
            if seen >= limit:
                return


class Text(NamedTuple):
    """One long row of numbers, one for each word and -1 between sentences. The words are numbered
    by how often they come, the most frequent first."""

    row: np.ndarray
    words: np.ndarray
    counts: np.ndarray


def renumbered(long, names):
    """Number the words anew by how often they come, and drop the rare ones."""
    many = np.bincount(long[long >= 0], minlength=len(names))
    order = np.argsort(-many, kind="stable")
    kept = order[many[order] >= RARE]
    new = np.full(len(many) + 1, -2, np.int32)  # the last place is for -1
    new[kept], new[-1] = np.arange(len(kept)), -1
    long = new[long]
    return Text(long[long != -2], names[kept], many[kept])


def numbered(file, limit):
    first, rows = {}, []
    for some in sentences(file, limit):
        rows.append(np.fromiter((first.setdefault(w, len(first)) for w in some), np.int32))
        rows.append(END)
    return renumbered(np.concatenate(rows), np.array(list(first)))


END = np.array([-1], np.int32)
plain = numbered(articles, WORDS)
print(f"{(plain.row >= 0).sum():,} words, {len(plain.words):,} different ones")
