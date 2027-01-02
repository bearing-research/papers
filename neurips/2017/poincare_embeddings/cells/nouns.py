# @name The nouns of WordNet
# @fetch wordnet_file https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/wordnet.zip
import zipfile

import numpy as np
import pandas as pd


def read_nouns(path):
    """Each meaning of a noun: its words, and the meanings right above it, as WordNet's
    own file has them. `@` is a kind of, `@i` a case of."""
    with zipfile.ZipFile(path) as box:
        lines = box.read("wordnet/data.noun").decode().splitlines()
    words, above, place = [], [], {}
    for line in lines:
        if line.startswith("  "):
            continue
        parts = line.split(" | ")[0].split()
        many = int(parts[3], 16)
        place[parts[0]] = len(words)
        words.append([w.lower() for w in parts[4 : 4 + 2 * many : 2]])
        rest = parts[5 + 2 * many :]
        above.append([rest[n + 1] for n in range(0, len(rest), 4) if rest[n] in ("@", "@i")])
    return words, [[place[one] for one in some] for some in above]


words, above = read_nouns(wordnet_file)


def all_above(number, known):
    """Everything above a meaning, however far."""
    if number not in known:
        known[number] = set().union(*({up} | all_above(up, known) for up in above[number]))
    return known[number]


known = {}
links = np.array(
    [(low, up) for low in range(len(words)) for up in sorted(all_above(low, known))], np.int32
)
# How many steps a meaning is below the top, by the shortest way.
depth = np.full(len(words), -1)
top = [n for n, ups in enumerate(above) if not ups]
depth[top] = 0
while (depth < 0).any():
    for number, ups in enumerate(above):
        near = [depth[up] for up in ups if depth[up] >= 0]
        if near and (depth[number] < 0 or min(near) + 1 < depth[number]):
            depth[number] = min(near) + 1
pd.DataFrame(
    {"nouns": [len(words)], "pairs, one a kind of the other": [len(links)], "tops": [len(top)]}
)
