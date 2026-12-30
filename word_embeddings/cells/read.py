# @name Download the most frequent words of two embeddings
import hashlib
import re
import urllib.request
import zlib

WORDS = 50_000
HUB = "https://huggingface.co/"
NEWS = (
    HUB + "NathaNn1111/word2vec-google-news-negative-300-bin/resolve/"
    "78856d4586b3a938134c9833d92139f2e056e369/GoogleNews-vectors-negative300.bin",
    69_400_000,
    "7429ba81d1171dc213206eaba701e3b90229f8182abf548a63b321c7aaf3c0c0",
)
WEB = (
    HUB + "stanfordnlp/glove/resolve/1db2080b2d94def6e5b0386a523102f9d8849e9d/glove.840B.300d.zip",
    50_000_000,
    "4c545a9750033f44cd302fde0aa3f0b8b5be08b3d287323a9f9f971b681a51b6",
)


def start_of(url, size, digest):
    """The first bytes of a file. Both files put frequent words first, so that is enough."""
    ask = urllib.request.Request(url, headers={"Range": f"bytes=0-{size - 1}"})
    with urllib.request.urlopen(ask, timeout=120) as answer:
        data = answer.read(size)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{url} is not the file this notebook was made with")
    return data


def read_word2vec(data, count):
    """Each word, a space, and 300 numbers of 4 bytes."""
    at, words, rows = data.index(b"\n") + 1, [], []
    for _ in range(count):
        space = data.index(b" ", at)
        words.append(data[at:space].decode())
        at = space + 1 + 1200
        rows.append(data[space + 1 : at])
    return words, np.frombuffer(b"".join(rows), "<f4").reshape(count, 300)


def read_glove(data):
    """The start of a zip file with one text file in it: a word and 300 numbers on a line."""
    header = 30 + sum(int.from_bytes(data[at : at + 2], "little") for at in (26, 28))
    lines = zlib.decompressobj(-15).decompress(data[header:]).split(b"\n")[:WORDS]
    parts = [line.decode().rsplit(" ", 300) for line in lines]
    return [p[0] for p in parts], np.array([p[1:] for p in parts], dtype=np.float32)


def unit(rows):
    return rows / np.linalg.norm(rows, axis=-1, keepdims=True)


def keep(words, vectors):
    """The paper's choice: words and phrases in small letters, shorter than 20. And two names."""
    chosen = [bool(re.fullmatch("[a-z_]{1,19}", w)) or w in ("Mary", "John") for w in words]
    index = {w: i for i, w in enumerate(w for w, c in zip(words, chosen, strict=True) if c)}
    return index, unit(vectors[chosen].astype(float))


# The word in the paper's title is the 57,255th, so it is read apart from the first 50,000.
words, vectors = read_word2vec(start_of(*NEWS), 57_255)
title_word = unit(vectors[words.index("computer_programmer")].astype(float))
# Of each embedding, where each word is, and its vectors, a row each and of length 1.
original = {
    "news (word2vec)": keep(words[:WORDS], vectors[:WORDS]),
    "web (GloVe)": keep(*read_glove(start_of(*WEB))),
}
NEWS_NAME, WEB_NAME = original
pd.DataFrame(
    [
        {
            "embedding": name,
            "words": len(index) - 2,
            "occupations among them": sum(w in index for w in occupations.index),
            "words gendered by definition": sum(w in index for w in GENDERED),
        }
        for name, (index, _) in original.items()
    ]
)
