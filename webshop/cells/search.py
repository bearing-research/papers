# @name Its search engine
# @timeout 1800
import re
from array import array

import numpy as np
import Stemmer

STOP = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such that the their then "
    "there these they this to was will with".split()
)
WORD = re.compile(
    r"\w+(?:(?:(?<=[^\W\d_])['’.:](?=[^\W\d_])|(?<=\d)['’.,;](?=\d))\w+)*",
)


def words(text):
    """The words of a text the way Lucene's English analyzer cuts them: lower case, no plural,
    no "the"."""
    stem = Stemmer.Stemmer("porter").stemWord
    cut = (word.removesuffix("'s").removesuffix("’s") for word in WORD.findall(text.lower()))
    return [stem(word) for word in cut if word not in STOP]


def options_of(product):
    """What a buyer can choose, such as color and size, each with its values."""
    given = product["customization_options"] or {}
    return {
        name.lower(): [v["value"].strip().replace("/", " | ").lower() for v in values]
        for name, values in given.items()
        if values is not None
    }


def bullets_of(product):
    small = product["small_description"]
    return small if isinstance(small, list) else [small]


def text_of(product):
    """What the search engine knows of a product."""
    options = ", and ".join(f"{k}: {', '.join(v)}" for k, v in options_of(product).items())
    parts = product["name"], product["full_description"], bullets_of(product)[0], options
    return " ".join(parts).lower()


def coarse(length):
    """Lucene keeps a text's length in one byte: exact up to 40, then only four binary digits."""
    over = np.maximum(length - 24, 0)
    drop = np.maximum(np.floor(np.log2(np.maximum(over, 1))).astype(int) - 3, 0)
    return np.where(length < 24, length, 24 + ((over >> drop) << drop))


class Search:
    """BM25 with Pyserini's settings, over the words that `queries` have in them."""

    def __init__(self, path, queries):
        wanted = sorted({word for query in queries for word in words(query)})
        self.numbers = {word: n for n, word in enumerate(wanted)}
        places, lengths, kinds, holders = array("q"), array("i"), array("i"), array("i")
        self.asins = []
        stem, known = Stemmer.Stemmer("porter").stemWord, {word: -2 for word in STOP}
        for doc, (start, end, product) in enumerate(raw_products(path)):
            length = 0
            for word in WORD.findall(text_of(product)):
                kind = known.get(word)
                if kind is None:
                    bare = word.removesuffix("'s").removesuffix("’s")
                    kind = -2 if bare in STOP else self.numbers.get(stem(bare), -1)
                    known[word] = kind
                length += kind > -2
                if kind >= 0:
                    kinds.append(kind)
                    holders.append(doc)
            places.extend((start, end))
            lengths.append(length)
            self.asins.append(product["asin"])
        self.where, self.lengths = np.array(places).reshape(-1, 2), np.array(lengths)
        pairs = np.array(kinds, np.int64) * len(lengths) + np.array(holders)
        pairs, self.often = np.unique(pairs, return_counts=True)
        self.kinds, self.holders = np.divmod(pairs, len(lengths))
        self.often = self.often.astype(np.float32)

    def shop(self, inside=None, k1=0.9, b=0.4):
        """Opens a shop with all the products, or with those `inside` marks."""
        kinds, holders, often, lengths = self.kinds, self.holders, self.often, self.lengths
        if inside is not None:
            some = inside[holders]
            kinds, holders, often = kinds[some], holders[some], often[some]
            lengths = lengths[inside]
        edges = np.searchsorted(kinds, np.arange(len(self.numbers) + 1))
        have = np.diff(edges)
        rare = np.log(1 + (len(lengths) - have + 0.5) / (have + 0.5))
        long = k1 * (1 - b + b * coarse(self.lengths) / lengths.mean())
        worth = (rare[kinds] * often / (often + long[holders])).astype(np.float32)

        def find(query, most=50):
            """Where the best products are in the file, best first."""
            score = np.zeros(len(self.lengths), np.float32)
            for word in words(query):
                if (kind := self.numbers.get(word)) is not None:
                    here = slice(edges[kind], edges[kind + 1])
                    score[holders[here]] += worth[here]
            best = np.argpartition(-score, 4 * most)[: 4 * most]
            best = best[score[best] > 0]
            return self.where[best[np.lexsort((best, -score[best]))][:most]]

        return find
