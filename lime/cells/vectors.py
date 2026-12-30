# @name Download word2vec's most frequent words
import hashlib
import time
import urllib.error
import urllib.request

WORD2VEC = (
    "https://huggingface.co/NathaNn1111/word2vec-google-news-negative-300-bin/resolve/"
    "78856d4586b3a938134c9833d92139f2e056e369/GoogleNews-vectors-negative300.bin",
    69_400_000,
    "7429ba81d1171dc213206eaba701e3b90229f8182abf548a63b321c7aaf3c0c0",
)


def frequent_words(url, size, digest, count=50_000):
    """The first words of word2vec's file, the most frequent, and their 300 numbers each."""
    ask = urllib.request.Request(url, headers={"Range": f"bytes=0-{size - 1}"})
    for tries_left in (2, 1, 0):
        try:
            with urllib.request.urlopen(ask, timeout=120) as answer:
                data = answer.read(size)
            break
        except urllib.error.HTTPError as error:
            if error.code != 429 or not tries_left:
                raise
            time.sleep(100)  # asked too often: Hugging Face counts over five minutes
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{url} is not the file this notebook was made with")
    at, vectors = data.index(b"\n") + 1, {}
    for _ in range(count):
        space = data.index(b" ", at)
        word, at = data[at:space].decode(), space + 1 + 1200
        vectors[word] = np.frombuffer(data[space + 1 : at], "<f4")
    return vectors


VECTORS = frequent_words(*WORD2VEC)
len(VECTORS)
