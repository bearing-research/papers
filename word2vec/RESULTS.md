# Distributed Representations of Words and Phrases, rebuilt

Tomas Mikolov, Ilya Sutskever, Kai Chen, Greg Corrado and Jeffrey Dean, NeurIPS 2013
([paper](https://arxiv.org/abs/1310.4546)).

Give every word a short row of numbers, and move them until each word can tell which words stand
near it. Then *king − man + woman* lands near *queen*. This paper, known by its program *word2vec*,
made the idea fast enough for billions of words, with three tricks that are still in use: a few
false words in place of the whole dictionary, a tree of words, and skipping most of the frequent
words.

This notebook writes the three tricks out in Python, learns from 20 million words of Wikipedia, and
asks the authors' own questions. The paper learned from a billion words of news, which are not
public. So every score here is lower than in the paper, and the question is only which way is
better.

**What came out**

- **More text is what counts.** Each doubling, from 2.4 to 20 million words, adds more right answers
  than another way to learn does. With false words it goes from 2.0 to 26.6%, with the tree from 4.2
  to 29.9%.
- **The ways to learn hardly differ on a text this short,** 29 to 32% with all words. Fifteen false
  words are a little better than the tree, five are not. Noise contrast, the older way that the
  paper beats, is ahead of false words here.
- **Skipping frequent words** makes learning about twice as fast. It helps the tree and fifteen
  false words by about 1.5 points, and costs the others 1.5 to 2.5. The paper's own bar, set for a
  billion words, leaves too little to learn from here, and the score falls to 9%.
- **The famous power 3/4** for drawing false words is far better than even odds, 27.5 against 14.9%.
  But drawing them as often as they come does just as well, 27.7%.
- **Phrases need more text.** At best 4% of the questions about them are answered right. Two words
  added up land near the wanted one 18% of the time, for example *mexico + currency* near *peso*.
  Neither word alone ever does.
- **Counting does well too** *(not in the paper)*. A table of which words stand near each other,
  made small with textbook algebra, gets 38.6% on the questions about frequent words, where five
  false words get 39.7 and fifteen get 47.4%.
  [Levy, Goldberg and Dagan](https://aclanthology.org/Q15-1016/) showed in 2015 how close the two
  can be.

Press **Run All**. The first run downloads 420 MB. The rest takes about an hour on four cores.

## Twenty million words of Wikipedia

<sub>**kind** python</sub>

```python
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
```

```text title="stdout"
19,625,938 words, 92,080 different ones
```

## How to learn words without labels

Take a word from the text and guess the words around it. Give each word a short row of numbers, its
vector, and move the vectors until the guesses are good. Words that keep the same company end up
close together. This is the *skip-gram* model.

The true score of a guess compares one word with every other word there is, which takes far too
long. The paper has two ways around it:

- **False words** (the paper's *negative sampling*). For each true neighbour, draw a few words by
  chance, and learn to tell the true one from the false.
- **The tree** (*hierarchical softmax*). Put all words at the leaves of a tree, and learn only the
  turns on the way to the true neighbour. Frequent words get short paths.

*Noise contrast* (Gutmann and Hyvärinen, 2010) is the older way that false words simplify: it also
takes into account how likely each false word was to be drawn.

The third trick is to **leave out frequent words**. *The* stands next to everything and tells
little, so most of its places are skipped, by a simple rule that spares rare words.

## Learn words from the words around them

<sub>**kind** python</sub>

```python
# @name Learn words from the words around them
import heapq
from typing import NamedTuple

from numba import get_num_threads, njit, prange

FALSE_WORDS = 1 << 22  # false words are drawn from a list this long


class Way(NamedTuple):
    """How to learn. The paper's settings, but for a text fifty times shorter: smaller vectors,
    four times through the text, and fewer frequent words left out."""

    how: str = "false words"  # or "noise contrast", or "tree"
    many: int = 5  # false words for each true one
    leave_out: float = 1e-4  # words more frequent than this are left out at random. 0: none are
    power: float = 0.75  # false words are drawn by frequency to this power
    size: int = 100
    window: int = 5
    rate: float = 0.025
    rounds: int = 4


def tree(counts):
    """Huffman's tree: frequent words get short paths. For each word, the inner nodes on the way
    from the root, and whether to turn right there."""
    size = len(counts)
    heap = [(int(c), n) for n, c in enumerate(counts)]
    heapq.heapify(heap)
    parent, right = np.zeros(2 * size - 1, np.int64), np.zeros(2 * size - 1, np.int8)
    for node in range(size, 2 * size - 1):
        (a, one), (b, other) = heapq.heappop(heap), heapq.heappop(heap)
        parent[one] = parent[other] = node
        right[other] = 1
        heapq.heappush(heap, (a + b, node))
    nodes, turns, ends = [], [], [0]
    for word in range(size):
        path, node = [], word
        while node != 2 * size - 2:
            path.append((parent[node] - size, right[node]))
            node = parent[node]
        for at, turn in reversed(path):
            nodes.append(at)
            turns.append(turn)
        ends.append(len(nodes))
    return np.array(ends), np.array(nodes, np.int32), np.array(turns, np.int8)


@njit(fastmath=True, inline="always")
def one_pair(inside, outside, bias, change, word, target, label, less, rate):
    """Move `target` toward `word` if they were seen together, and away if not."""
    # No views of rows here: all threads would count them in one place, and wait for each other.
    score = bias[target] - less
    for d in range(inside.shape[1]):
        score += inside[word, d] * outside[target, d]
    # In single precision throughout, or the next loop takes much longer.
    step = np.float32(rate * (label - 1 / (1 + np.exp(-score))))
    for d in range(inside.shape[1]):
        change[d] += step * outside[target, d]
        outside[target, d] += step * inside[word, d]
    return step


@njit(parallel=True, fastmath=True)
def run(text, keep, false, noise, ends, nodes, turns, inside, outside, bias, setup):
    """Several threads go through the text at once and change the same vectors without waiting for
    each other, as the authors' program does. So no two runs are quite the same."""
    how, many, window, rate, rounds, seed = setup
    threads = get_num_threads()
    size = inside.shape[1]
    part = len(text) // threads
    for thread in prange(threads):
        dice = np.uint64(seed * 1000 + thread + 1)
        change, held = np.zeros(size, np.float32), np.empty(1000, np.int64)
        for a_round in range(rounds):
            at, stop = thread * part, (thread + 1) * part
            while at < stop:
                done = (a_round + (at - thread * part) / part) / rounds
                now = np.float32(rate * max(1 - done, 1e-4))
                length = 0
                while at < stop and length < 1000:
                    word = text[at]
                    at += 1
                    if word < 0:
                        break
                    dice = dice * np.uint64(25214903917) + np.uint64(11)
                    if keep[word] * 65536 > (dice >> np.uint64(16)) & np.uint64(0xFFFF):
                        held[length] = word
                        length += 1
                for here in range(length):
                    dice = dice * np.uint64(25214903917) + np.uint64(11)
                    near = window - int((dice >> np.uint64(16)) % np.uint64(window))
                    true = held[here]
                    for there in range(max(0, here - near), min(length, here + near + 1)):
                        if there == here:
                            continue
                        word = held[there]
                        change[:] = 0
                        if how == 2:
                            for n in range(ends[true], ends[true + 1]):
                                one_pair(
                                    inside, outside, bias, change, word, nodes[n],
                                    np.float32(1 - turns[n]), np.float32(0), now,
                                )  # fmt: skip
                        else:
                            for n in range(many + 1):
                                target, label = true, np.float32(1)
                                if n:
                                    dice = dice * np.uint64(25214903917) + np.uint64(11)
                                    drawn = (dice >> np.uint64(16)) % np.uint64(len(false))
                                    target, label = false[drawn], np.float32(0)
                                    if target == true:
                                        continue
                                less = noise[target] if how == 1 else np.float32(0)
                                step = one_pair(
                                    inside, outside, bias, change, word, target, label, less, now
                                )
                                if how == 1:
                                    bias[target] += step
                        for d in range(size):
                            inside[word, d] += change[d]


HOWS = ("false words", "noise contrast", "tree")


def learn(way, text, seed=0):
    """A vector for each word."""
    share = text.counts / text.counts.sum()
    keep = np.ones(len(share), np.float32)
    if way.leave_out:
        keep = np.minimum(1, np.sqrt(way.leave_out / share)).astype(np.float32)
    odds = text.counts**way.power / (text.counts**way.power).sum()
    false = np.repeat(np.arange(len(odds)), np.ceil(odds * FALSE_WORDS).astype(int))
    rng = np.random.default_rng(seed)
    inside = ((rng.random((len(odds), way.size)) - 0.5) / way.size).astype(np.float32)
    outside, bias = np.zeros_like(inside), np.zeros(len(odds), np.float32)
    noise = np.log(way.many * odds).astype(np.float32)
    if way.how == "noise contrast":
        bias[:] = np.log(share)
    branches = tree(text.counts if way.how == "tree" else text.counts[:2])
    setup = (HOWS.index(way.how), way.many, way.window, way.rate, way.rounds, seed)
    false = false.astype(np.int32)
    run(text.row, keep, false, noise, *branches, inside, outside, bias, setup)
    return inside
```

## Questions with one right answer

<sub>**kind** python</sub>

```python
# @name Questions with one right answer
# @fetch asked_words https://raw.githubusercontent.com/tmikolov/word2vec/master/questions-words.txt
def questions(file, text):
    """The authors' questions, such as *Athens is to Greece as Baghdad is to what?*, where all four
    words are known. Grammar, such as *amazing, amazingly*, is kept apart from the rest."""
    number = {word: n for n, word in enumerate(text.words)}
    rows, kinds, kind = [], [], ""
    for line in file.read_text().lower().splitlines():
        if line.startswith(":"):
            kind = line[2:]
        elif all(word in number for word in line.split()):
            rows.append([number[word] for word in line.split()])
            kinds.append(kind)
    return np.array(rows), np.array(kinds)


def answers(vectors, asked, only_third=False):
    """Which are answered right: b - a + c, and the nearest word that is not one of the three."""
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    right = []
    for some in np.array_split(asked, max(1, len(asked) // 500)):
        a, b, c, d = some.T
        close = (unit[c] if only_third else unit[b] - unit[a] + unit[c]) @ unit.T
        for one in (a, b, c):
            close[np.arange(len(some)), one] = -np.inf
        right.append(close.argmax(axis=1) == d)
    return np.concatenate(right)


asked, kinds = questions(asked_words, plain)
grammar = np.char.startswith(kinds, "gram")
print(f"{len(asked):,} questions, {grammar.sum():,} of them on grammar")
```

```text title="stdout"
17,711 questions, 10,219 of them on grammar
```

## Which way is best?

Each way learns twice, from different first numbers, once with all words and once with most of the
frequent ones left out. The test is the authors' own list of questions, such as *Athens is to Greece
as Baghdad is to what?* The answer is the word nearest to *Greece − Athens + Baghdad*, and only the
exact word counts.

## The paper's table, again

<sub>**kind** python</sub>

```python
# @name The paper's table, again
# @timeout 7200
from time import perf_counter

WAYS = {
    "5 false words": Way(),
    "15 false words": Way(many=15),
    "tree": Way(how="tree"),
    "noise contrast, 5": Way(how="noise contrast"),
}


def judged(way, seed=0, text=plain, asked=asked, **changed):
    way = way._replace(**changed)
    began = perf_counter()
    vectors = learn(way, text, seed)
    minutes = (perf_counter() - began) / 60
    return vectors, minutes, answers(vectors, asked)


def scored(right, minutes):
    return {
        "minutes": minutes,
        "grammar": 100 * right[grammar].mean(),
        "meaning": 100 * right[~grammar].mean(),
        "all": 100 * right.mean(),
    }


rows, vectors, rights = [], {}, {}
for name, way in WAYS.items():
    for start in range(2):
        for part in (0.0, Way().leave_out):
            learned, minutes, right = judged(way, start, leave_out=part)
            rows.append(
                {"way": name, "left out": part > 0, "start": start} | scored(right, minutes)
            )
            rights[name, part > 0, start] = right
            if start == 0 and part:
                vectors[name] = learned
ways = pd.DataFrame(rows)
ways.drop(columns="start").groupby(["left out", "way"], sort=False).mean().reset_index().round(1)
```

**Output**

| left out | way | minutes | grammar | meaning | all |
| --- | --- | --- | --- | --- | --- |
| False | 5 false words | 1.9 | 31.9 | 25.1 | 29 |
| True | 5 false words | 0.8 | 29.6 | 24.7 | 27.5 |
| False | 15 false words | 8.1 | 32.1 | 28.2 | 30.4 |
| True | 15 false words | 3.2 | 32.3 | 31.5 | 32 |
| False | tree | 3.6 | 28.7 | 29.2 | 28.9 |
| True | tree | 2 | 27.7 | 34.4 | 30.5 |
| False | noise contrast, 5 | 2.5 | 33.1 | 30 | 31.8 |
| True | noise contrast, 5 | 1.1 | 31.9 | 25.6 | 29.3 |

## Four ways to learn, with and without the frequent words

<sub>**kind** python</sub>

```python
# @name Four ways to learn, with and without the frequent words
import matplotlib.pyplot as plt

plt.style.use("strata")
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
places = {name: -n for n, name in enumerate(WAYS)}
for color, (part, some) in zip(("C1", "C0"), ways.groupby("left out"), strict=True):
    label = "frequent words left out" if part else "all words"
    for ax, what in ((left, "all"), (right, "minutes")):
        ax.scatter(some[what], some["way"].map(places), color=color, s=60, alpha=0.8, label=label)
left.set_yticks(list(places.values()), list(places))
left.set(xlabel="questions answered right, %", title="Analogies")
right.set(xlabel="minutes to learn", title="Time")
right.set_xlim(left=0)
left.legend(loc="lower center", bbox_to_anchor=(1.0, -0.45), ncols=2)
fig
```

![cell output](results/1.png)

### How much to leave out?

A word is left out more often the further its share of the text lies above a bar. The paper puts the
bar at 0.00001, for a billion words. This text is fifty times shorter, so the table above has it at
0.0001. Here are a higher bar and the paper's.

## How much to leave out

<sub>**kind** python</sub>

```python
# @name How much to leave out
# @timeout 3600
# None, and 0.0001, are in the table above.
bars = pd.DataFrame(
    [
        {"left out above a share of": f"{part:.0e}"} | scored(right, minutes)
        for part in (1e-3, 1e-5)
        for _, minutes, right in [judged(Way(), leave_out=part)]
    ]
)
bars.round(1)
```

**Output**

| left out above a share of | minutes | grammar | meaning | all |
| --- | --- | --- | --- | --- |
| 1e-03 | 1.5 | 32.6 | 25.5 | 29.6 |
| 1e-05 | 0.6 | 10.4 | 7.9 | 9.4 |

## Countries and their capitals, seen from their largest differences

<sub>**kind** python</sub>

```python
# @name Countries and their capitals, seen from their largest differences
PAIRS = """
china beijing russia moscow japan tokyo turkey ankara poland warsaw germany berlin france paris
italy rome greece athens spain madrid portugal lisbon egypt cairo iran tehran austria vienna
""".split()
LOWER = "ankara warsaw japan poland italy".split()
number = {name: n for n, name in enumerate(plain.words)}
places = vectors["5 false words"][[number[name] for name in PAIRS]]
places = places - places.mean(axis=0)
flat = places @ np.linalg.svd(places, full_matrices=False)[2][:2].T
plt.style.use("strata")
fig, ax = plt.subplots(figsize=(7.5, 5.5))
ax.plot(flat[:, 0].reshape(-1, 2).T, flat[:, 1].reshape(-1, 2).T, color="0.75", lw=1.5, zorder=1)
for start, color, kind in ((0, "C0", "country"), (1, "C1", "capital")):
    ax.scatter(*flat[start::2].T, color=color, s=30, label=kind, zorder=2)
for name, (x, y) in zip(PAIRS, flat, strict=True):
    # Countries to the left of their points and capitals to the right, or below where two are close.
    side, down = (-6, "right") if name in PAIRS[::2] else (6, "left"), name in LOWER
    ax.annotate(
        name.title(), (x, y), xytext=(side[0], -9 if down else 2), textcoords="offset points",
        fontsize=9, ha=side[1],
    )  # fmt: skip
ax.margins(0.1)
ax.set(xticks=[], yticks=[])
ax.legend()
fig
```

![cell output](results/2.png)

## Rare words

Leaving out frequent words should help the rare ones most, says the paper. Here the questions are
split in two halves by the rarest word in each.

## Is it better for rare words?

<sub>**kind** python</sub>

```python
# @name Is it better for rare words?
# A question is as rare as its rarest word.
rarest = plain.counts[asked].min(axis=1)
halves = {"rarer half": rarest <= np.median(rarest), "other half": rarest > np.median(rarest)}
rare = pd.DataFrame(
    [
        {"way": name, "questions": half, "left out": part, "start": start}
        | {"right": 100 * right[some].mean()}
        for (name, part, start), right in rights.items()
        for half, some in halves.items()
    ]
)
shown = rare.pivot_table(index=["way", "questions"], columns="left out", values="right", sort=False)
shown.columns = ["with all words", "frequent ones left out"]
shown.reset_index().round(1)
```

**Output**

| way | questions | with all words | frequent ones left out |
| --- | --- | --- | --- |
| 5 false words | rarer half | 15.8 | 14.1 |
| 5 false words | other half | 42.7 | 41.5 |
| 15 false words | rarer half | 17.4 | 17.5 |
| 15 false words | other half | 44 | 47 |
| tree | rarer half | 19.2 | 20.3 |
| tree | other half | 38.9 | 41.1 |
| noise contrast, 5 | rarer half | 18.4 | 14.6 |
| noise contrast, 5 | other half | 45.6 | 44.5 |

## Which false words to draw?

False words could be drawn as often as they come in the text (power 1), all with the same odds
(power 0), or in between. The paper found that the power 3/4 beats both by far, and gives no
numbers.

## Which false words?

<sub>**kind** python</sub>

```python
# @name Which false words?
# @timeout 7200
powers = pd.DataFrame(
    [
        {"power": power, "start": start} | scored(right, minutes)
        for power in (0.0, 1.0)
        for start in range(2)
        for _, minutes, right in [judged(Way(), start, power=power)]
    ]
    + [
        {"power": 0.75, "start": start} | scored(rights["5 false words", True, start], np.nan)
        for start in range(2)
    ]
)
powers.groupby("power")[["grammar", "meaning", "all"]].mean().reset_index().round(1)
```

**Output**

| power | grammar | meaning | all |
| --- | --- | --- | --- |
| 0 | 18 | 10.8 | 14.9 |
| 0.8 | 29.6 | 24.7 | 27.5 |
| 1 | 30.7 | 23.5 | 27.7 |

## Phrases

*New York Times* is not a sum of its words. The paper first joins words that come together much more
often than chance would have it, and then learns a vector for the whole phrase. The authors' second
list asks about phrases, such as newspapers, teams and airlines.

## Find the phrases

<sub>**kind** python</sub>

```python
# @name Find the phrases
# @fetch asked_phrases https://raw.githubusercontent.com/tmikolov/word2vec/master/questions-phrases.txt
@njit
def joined(row, pairs, new, size):
    """Put one number in place of two words that form a phrase, from left to right."""
    out, end, at = np.empty(len(row), np.int32), 0, 0
    while at < len(row):
        out[end] = row[at]
        if at + 1 < len(row) and row[at] >= 0 and row[at + 1] >= 0:
            key = np.int64(row[at]) * size + row[at + 1]
            where = np.searchsorted(pairs, key)
            if where < len(pairs) and pairs[where] == key:
                out[end] = new + where
                at += 1
        end += 1
        at += 1
    return out[:end]


def with_phrases(text, least):
    """Two words are a phrase if they come together far more often than their counts suggest."""
    row, size = text.row, np.int64(len(text.words))
    together = (row[:-1] >= 0) & (row[1:] >= 0)
    keys = np.sort(row[:-1][together] * size + row[1:][together])
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    pairs, many = keys[starts], np.diff(np.r_[starts, len(keys)])
    one, other = pairs // size, pairs % size
    score = (many - RARE) / (text.counts[one] * text.counts[other]) * text.counts.sum()
    pairs = pairs[score > least]
    names = np.char.add(np.char.add(text.words[pairs // size], "_"), text.words[pairs % size])
    return renumbered(joined(row, pairs, size, size), np.concatenate([text.words, names]))


# Twice, the second time with a lower bar, so that phrases of three and four words are found too.
texts = {"with phrases": with_phrases(with_phrases(plain, 200), 100)}
with_them = texts["with phrases"].words
asked_too, _ = questions(asked_phrases, texts["with phrases"])
has = np.char.find(with_them, "_") >= 0
print(
    f"{has.sum():,} of {len(has):,} are phrases, {len(asked_too):,} of 3,218 questions can be asked"
)
pd.Series(with_them[has][:12]).to_frame("the most frequent")
```

**Output**

| the most frequent |
| --- |
| united_states |
| th_century |
| has_been |
| can_be |
| have_been |
| more_than |
| new_york |
| did_not |
| high_school |
| at_least |
| united_kingdom |
| rather_than |

```text title="stdout"
47,316 of 134,617 are phrases, 1,002 of 3,218 questions can be asked
```

## The paper's table of phrases, again

<sub>**kind** python</sub>

```python
# @name The paper's table of phrases, again
# @timeout 7200
rows, phrase_vectors, phrased = [], {}, texts["with phrases"]
for name in ("5 false words", "15 false words", "tree"):
    for part in (0.0, Way().leave_out):
        learned, _, right = judged(WAYS[name], 0, phrased, asked_too, leave_out=part)
        rows.append({"way": name, "left out": part > 0, "right": 100 * right.mean()})
        if part:
            phrase_vectors[name] = learned
phrase_ways = pd.DataFrame(rows).pivot(index="way", columns="left out", values="right")
phrase_ways = phrase_ways.loc[list(dict.fromkeys(row["way"] for row in rows))]
phrase_ways.columns = ["with all words", "frequent ones left out"]
phrase_ways.reset_index().round(1)
```

**Output**

| way | with all words | frequent ones left out |
| --- | --- | --- |
| 5 false words | 1.7 | 0.9 |
| 15 false words | 4.1 | 2.2 |
| tree | 4.2 | 3.5 |

## Add two words

The surprise of the paper is that plain addition makes sense: *Vietnam + capital* lands near
*Hanoi*. Its table shows five examples. Here is a longer list, written down before looking at any
result, with a check that the paper leaves out: is the wanted word perhaps already near one of the
two words alone?

## Add two words

<sub>**kind** python</sub>

```python
# @name Add two words
# Written before looking at any sum.
SUMS = """
france capital paris, germany capital berlin, italy capital rome, spain capital madrid,
russia capital moscow, japan capital tokyo, china capital beijing, greece capital athens,
egypt capital cairo, austria capital vienna, poland capital warsaw, vietnam capital hanoi,
japan currency yen, china currency yuan, india currency rupee, russia currency ruble,
mexico currency peso, poland currency zloty, korea currency won, thailand currency baht,
brazil language portuguese, mexico language spanish, austria language german,
israel language hebrew, iran language persian, egypt language arabic,
russia river volga, egypt river nile, germany river rhine, france river seine,
england river thames, china river yangtze, india river ganges, iraq river tigris,
germany airline lufthansa, australia airline qantas, france airline air_france,
france composer debussy, germany composer bach, austria composer mozart
"""


def nearest_five(vector, unit, but):
    close = unit @ vector
    close[list(but)] = -np.inf
    return set(np.argsort(-close)[:5])


def sums(vectors, text):
    """How often is the wanted word among the five nearest to the sum, and to each word alone?"""
    number = {word: n for n, word in enumerate(text.words)}
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    found = []
    for line in SUMS.replace("\n", " ").split(","):
        names = line.split()
        if all(name in number for name in names):
            one, other, wanted = (number[name] for name in names)
            asked_of = {"sum": unit[one] + unit[other], "first": unit[one], "second": unit[other]}
            hits = {k: wanted in nearest_five(v, unit, (one, other)) for k, v in asked_of.items()}
            near = nearest_five(asked_of["sum"], unit, (one, other))
            best = ", ".join(text.words[sorted(near, key=lambda n: -unit[n] @ asked_of["sum"])])
            found.append(
                {"words": " + ".join(names[:2]), "wanted": names[2]} | hits | {"near": best}
            )
    return pd.DataFrame(found)


added = sums(phrase_vectors["tree"], texts["with phrases"])
print(added[["sum", "first", "second"]].mean().mul(100).round(0).to_dict())
added
```

**Output**

| words | wanted | sum | first | second | near |
| --- | --- | --- | --- | --- | --- |
| france + capital | paris | False | False | False | battles_involving, old_swiss_confederacy, hungarian_expatriate_sportspeople, eastern_rumelia, triple_entente |
| germany + capital | berlin | False | False | False | standard_gauge_locomotives, romania_serbia, czech_republic_slovakia, holocaust_locations, present_day_slovakia |
| italy + capital | rome | False | False | False | romanian_expatriate_sportspeople, romania_serbia, standard_gauge_locomotives, hungarian_expatriate_sportspeople, eastern_rumelia |
| spain + capital | madrid | False | False | False | captaincy_general, portugal, viceroyalty, old_swiss_confederacy, former_nuts_statistical |
| russia + capital | moscow | False | False | False | historic_jewish_communities, ukrainian_expatriate_sportspeople, poland_ukraine, olympic_biathletes, luhansk_oblast |
| japan + capital | tokyo | False | False | False | asian_games_bronze_medalists, kinmen, asian_games_gold_medalists, china, qashqai |
| china + capital | beijing | False | False | False | kinmen, inner_mongolia, radcliffe_line, jiangxi, asian_games_bronze_medalists |
| greece + capital | athens | False | False | False | eastern_rumelia, macedonia, kosovo_montenegro, ancient_greek_archaeological_sites, thrace |
| egypt + capital | cairo | False | False | False | arabia_petraea, ptolemaic_kingdom, mysia, upper_mesopotamia, palaestina |
| austria + capital | vienna | False | False | False | romania_serbia, czech_republic_slovakia, styria, slovakia_slovenia, standard_gauge_locomotives |
| poland + capital | warsaw | False | False | False | historic_jewish_communities, romania_serbia, standard_gauge_locomotives, czech_republic_slovakia, slovakia_slovenia |
| vietnam + capital | hanoi | False | False | False | thailand_laos, thailand_cambodia, cambodia_laos, laos_thailand, india_nepal |
| japan + currency | yen | False | False | False | renminbi, currencies, taiwan, singapore_malaysia, china |
| china + currency | yuan | False | False | False | renminbi, currencies, monetary_authority, taiwan, brunei |
| india + currency | rupee | False | False | False | north_borneo, monetary_authority, renminbi, malaysia_singapore, bangladesh |
| russia + currency | ruble | False | False | False | established_diplomatic_relations, belarus, ukrainian_expatriate_sportspeople, former_soviet_republics, currencies |
| mexico + currency | peso | True | False | False | paraguay_peru, ecuador, chile, peso, bolivia_peru |
| korea + currency | won | False | False | False | china, taiwan, renminbi, monetary_authority, asian_games_bronze_medalists |
| thailand + currency | baht | False | False | False | taiwan, thailand_indonesia, indonesia_malaysia, thailand_cambodia, malaysia_indonesia |
| brazil + language | portuguese | False | False | False | quechuan, iso_code, bolivia_peru, indigenous_languages, widely_spoken |

*…showing 20 of 38 rows*

```text title="stdout"
{'sum': 18.0, 'first': 0.0, 'second': 0.0}
```

## More text

The paper's best vectors came from the largest text, 33 billion words. Here is the same idea from
below: a part of the text, doubled three times.

## Does more text help?

<sub>**kind** python</sub>

```python
# @name Does more text help?
# @timeout 3600
def from_part(way, part):
    """Learn from the first part of the text alone, with its own words and counts, and score it on
    all the questions. One with a word that this part has fewer than five times is wrong."""
    text = renumbered(plain.row[: len(plain.row) // part], plain.words)
    number = {word: n for n, word in enumerate(text.words)}
    here = np.array([number.get(word, -1) for word in plain.words])[asked]
    known, right = (here >= 0).all(axis=1), np.zeros(len(asked), bool)
    right[known] = answers(learn(way, text), here[known])
    return text.counts.sum() / 1e6, right


growth = []
for name in ("5 false words", "tree"):
    for part in (8, 4, 2):
        words, right = from_part(WAYS[name], part)
        growth.append({"words, millions": round(words, 1), "way": name, "all": 100 * right.mean()})
    whole = {"words, millions": round(plain.counts.sum() / 1e6, 1), "way": name}
    growth.append(whole | {"all": 100 * rights[name, True, 0].mean()})
growth = pd.DataFrame(growth)
growth.pivot(index="words, millions", columns="way", values="all").reset_index().round(1)
```

**Output**

| words, millions | 5 false words | tree |
| --- | --- | --- |
| 2.4 | 2 | 4.2 |
| 4.9 | 6.7 | 11.2 |
| 9.8 | 15.6 | 21.4 |
| 19.6 | 26.6 | 29.9 |

## Is it the learning, or the counting?

The next question came from others. [Levy, Goldberg and Dagan](https://aclanthology.org/Q15-1016/)
(2015) filled a table with how often each two words stand near each other, used the same small
tricks as the paper, and made the table small with textbook algebra. It did about as well. The table
below does this, on the questions about the most frequent words.

Its last column is a warning by [Linzen](https://aclanthology.org/W16-2503/) (2016): how many
questions are answered right by the word nearest to the third word, with the first two ignored?

## Or just count

<sub>**kind** python</sub>

```python
# @name Or just count
# @timeout 3600
COUNTED = 20_000  # the most frequent words: a table of all pairs has to fit in memory


@njit(parallel=True)
def neighbours(row, keep, size, window, seed=1):
    """How often each two words stand near each other. Near ones count more, as they do for a
    window whose width is drawn by chance."""
    threads = 4
    table = np.zeros((size, size), np.float32)
    for block in prange(threads):
        # Each thread fills its own rows of the table, and reads all of the text.
        low, high = block * size // threads, (block + 1) * size // threads
        dice, held, at = np.uint64(seed), np.empty(1000, np.int64), 0
        while at < len(row):
            length = 0
            while at < len(row) and length < 1000:
                word = row[at]
                at += 1
                if word < 0:
                    break
                dice = dice * np.uint64(25214903917) + np.uint64(11)
                if keep[word] * 65536 > (dice >> np.uint64(16)) & np.uint64(0xFFFF):
                    held[length] = word
                    length += 1
            for here in range(length):
                word = held[here]
                if low <= word < high:
                    for there in range(max(0, here - window), min(length, here + window + 1)):
                        if there != here and held[there] < size:
                            far = abs(there - here)
                            table[word, held[there]] += (window + 1 - far) / window
    return table


def main_directions(table, many, rounds=4):
    """The strongest directions of a large table, from a few passes over it (Halko, 2011)."""
    draws = np.random.default_rng(0).standard_normal((table.shape[1], many + 50))
    some, _ = np.linalg.qr(table @ draws.astype(np.float32))
    for _ in range(rounds):
        other, _ = np.linalg.qr(table.T @ some)
        some, _ = np.linalg.qr(table @ other)
    left, strength, _ = np.linalg.svd(some.T @ table, full_matrices=False)
    return (some @ left)[:, :many], strength[:many]


share = plain.counts / plain.counts.sum()
keep = np.minimum(1, np.sqrt(Way().leave_out / share)).astype(np.float32)
table = neighbours(plain.row, keep, COUNTED, 5)
by_word, by_near = table.sum(axis=1), table.sum(axis=0) ** 0.75
with np.errstate(divide="ignore"):
    table = np.log(table * by_near.sum() / by_word[:, None] / by_near)
table = np.maximum(table, 0)
left, strength = main_directions(table, 100)
counted = (left * np.sqrt(strength)).astype(np.float32)
del table
known = (asked < COUNTED).all(axis=1)
against = pd.DataFrame(
    [
        {"words from": name}
        | {
            "grammar": 100 * right[grammar[known]].mean(),
            "meaning": 100 * right[~grammar[known]].mean(),
        }
        | {"all": 100 * right.mean(), "all, by the third word alone": 100 * third.mean()}
        for name, some in {"counting": counted, **vectors}.items()
        for right in [answers(some[:COUNTED], asked[known])]
        for third in [answers(some[:COUNTED], asked[known], only_third=True)]
    ]
)
print(f"{known.sum():,} questions have only the {COUNTED:,} most frequent words")
against.round(1)
```

**Output**

| words from | grammar | meaning | all | all, by the third word alone |
| --- | --- | --- | --- | --- |
| counting | 42.5 | 31.2 | 38.6 | 13.6 |
| 5 false words | 42 | 35.2 | 39.7 | 12.4 |
| 15 false words | 48.1 | 46.1 | 47.4 | 15.9 |
| tree | 39.1 | 45.4 | 41.3 | 15.4 |
| noise contrast, 5 | 47.6 | 38 | 44.3 | 14 |

```text title="stdout"
10,295 questions have only the 20,000 most frequent words
```

## The paper, sentence by sentence

Each line is something the paper says, with what this notebook found. A line *holds* when it passes
a mark that was set before the results.

## What the paper says, checked

<sub>**kind** python</sub>

```python
# @name What the paper says, checked
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    if not marks:
        raise ValueError("nothing was checked")
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


def between(values, digits=1):
    return f"{min(values):.{digits}f} to {max(values):.{digits}f}"


def clearly(one, other, count):
    """Whether one share of right answers, in %, is above another by more than chance gives."""
    return one - other > 2 * (100 * (one + other) / count) ** 0.5


def of(way, left_out, what="all"):
    """What each start reached."""
    chosen = ways[(ways["way"] == way) & (ways["left out"] == left_out)]
    return chosen[what].to_numpy()


few, many, branch, contrast = WAYS
saved = {name: of(name, False, "minutes") / of(name, True, "minutes") for name in (few, branch)}
rarer = rare[rare["questions"] == "rarer half"].groupby(["way", "left out"])["right"]
low, high = rarer.min(), rarer.max()
by_power = powers.groupby("power")["all"]
phrase_right = phrase_ways["frequent ones left out"]
grown = growth.pivot(index="words, millions", columns="way", values="all")
together, first, second = (100 * added[what].mean() for what in ("sum", "first", "second"))
claims = pd.DataFrame(
    [
        (
            "False words beat the tree on analogies",
            f"{between(of(few, False))}% right with 5 and {between(of(many, False))}% with 15, "
            f"against {between(of(branch, False))}% with the tree",
            word(of(name, False).min() > of(branch, False).max() for name in (few, many)),
        ),
        (
            "They are a little better than noise contrast",
            f"{between(of(few, False))}% against {between(of(contrast, False))}%",
            word([of(few, False).min() > of(contrast, False).max()]),
        ),
        (
            "Leaving out most of the frequent words is several times faster, and better",
            f"{between(np.concatenate(list(saved.values())))} times as fast; {few} from "
            f"{of(few, False).mean():.1f} to {of(few, True).mean():.1f}%, the tree from "
            f"{of(branch, False).mean():.1f} to {of(branch, True).mean():.1f}%",
            word(
                mark
                for name in (few, branch)
                for mark in (saved[name].min() >= 2, of(name, True).min() > of(name, False).max())
            ),
        ),
        (
            "It makes rare words better",
            f"rarer half of the questions: {few} from {rarer.mean()[few, False]:.1f} to "
            f"{rarer.mean()[few, True]:.1f}%, the tree from {rarer.mean()[branch, False]:.1f} to "
            f"{rarer.mean()[branch, True]:.1f}%",
            word(low[name, True] > high[name, False] for name in (few, branch)),
        ),
        (
            "False words are best drawn by frequency to the power 3/4",
            f"{by_power.mean()[0.75]:.1f}% right, against {by_power.mean()[1.0]:.1f}% by plain "
            f"frequency and {by_power.mean()[0.0]:.1f}% with even odds",
            word(by_power.min()[0.75] > by_power.max()[other] for other in (0.0, 1.0)),
        ),
        (
            "For phrases the tree is best, once frequent words are left out",
            f"{phrase_right[branch]:.1f}% right, against {phrase_right[many]:.1f} and "
            f"{phrase_right[few]:.1f}% with 15 and 5 false words",
            word(
                clearly(phrase_right[branch], phrase_right[name], len(asked_too))
                for name in (few, many)
            ),
        ),
        (
            "Adding two words gives what they mean together",
            f"the wanted word is among the nearest five of {together:.0f}% of {len(added)} sums, "
            f"and of {first:.0f} and {second:.0f}% of the words alone",
            word([together >= 50, together > max(first, second)]),
        ),
        (
            "More text makes better words",
            "; ".join(
                f"{name}: " + ", ".join(f"{right:.1f}" for right in grown[name])
                for name in (few, branch)
            )
            + "% right as the text doubles",
            word((np.diff(grown[name]) > 0).all() for name in (few, branch)),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
```

**Output**

| the paper says | here | verdict |
| --- | --- | --- |
| False words beat the tree on analogies | 28.6 to 29.4% right with 5 and 29.8 to 31.1% with 15, against 28.9 to 28.9% with the tree | in part |
| They are a little better than noise contrast | 28.6 to 29.4% against 31.2 to 32.3% | does not hold |
| Leaving out most of the frequent words is several times faster, and better | 1.8 to 2.4 times as fast; 5 false words from 29.0 to 27.5%, the tree from 28.9 to 30.5% | in part |
| It makes rare words better | rarer half of the questions: 5 false words from 15.8 to 14.1%, the tree from 19.2 to 20.3% | in part |
| False words are best drawn by frequency to the power 3/4 | 27.5% right, against 27.7% by plain frequency and 14.9% with even odds | in part |
| For phrases the tree is best, once frequent words are left out | 3.5% right, against 2.2 and 0.9% with 15 and 5 false words | in part |
| Adding two words gives what they mean together | the wanted word is among the nearest five of 18% of 38 sums, and of 0 and 0% of the words alone | in part |
| More text makes better words | 5 false words: 2.0, 6.7, 15.6, 26.6; tree: 4.2, 11.2, 21.4, 29.9% right as the text doubles | holds |

## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. One mark became
stricter: so few phrases are answered right that the tree now has to lead by more than chance gives.
What differs from the paper, and what was settled later:

- **The text.** The paper learned from a billion words of Google's own news, which are not public.
  Here it is 20 million words of Wikipedia, gone through four times. So the scores are lower, and
  what counts is which way is better.
- **The bar for frequent words** is ten times as high as the paper's. In trials on ten million words
  the paper's bar left too little to learn from, as one more table shows for this text.
- **Four times through the text**, where a billion words need one. In a trial, 80 million words read
  once did about as well on single words, and no better on phrases.
- **The vectors** have 100 numbers, not 300, for time.
- **More text** goes twice as far with each step here, up to the whole text. The paper went to 33
  billion words, with other settings, and compared with 6 billion.
- **The rest is the paper's**: five words to each side, words seen fewer than five times dropped.
  The first size of the steps, 0.025, is that of the authors' program.
- **Two starts** for each way. Several threads change the same vectors at once, as in the authors'
  program, so a second run gives slightly other numbers.

## The main claims, tested

<sub>**kind** python</sub>

```python
# @name The main claims, tested
NOTHING = ("", "not tested")
WHERE = (
    "abstract; section 3; table 1",
    "section 3; table 1",
    "sections 2.3 and 3; table 1",
    "section 2.3",
    "section 2.2",
    "section 4.1; table 3",
    "section 5; table 5",
    "section 4.1",
)
scores = against.set_index("words from")
by_counting, by_learning = scores["all"]["counting"], scores["all"].drop("counting")
BEYOND = {
    0: (
        f"does counting do as well: {by_counting:.1f}% right, against {between(by_learning)}% by "
        "learning",
        word(by_counting >= by_learning - 3),
    ),
}
main_claims = pd.DataFrame(
    [
        (says, where, here, there, *BEYOND.get(n, NOTHING))
        for n, ((says, here, there), where) in enumerate(
            zip(claims.itertuples(index=False), WHERE, strict=True)
        )
    ],
    columns=["main claim", "where", "on its own setup", "there", "beyond it", "beyond"],
)
main_claims
```

**Output**

| main claim | where | on its own setup | there | beyond it | beyond |
| --- | --- | --- | --- | --- | --- |
| False words beat the tree on analogies | abstract; section 3; table 1 | 28.6 to 29.4% right with 5 and 29.8 to 31.1% with 15, against 28.9 to 28.9% with the tree | in part | does counting do as well: 38.6% right, against 39.7 to 47.4% by learning | in part |
| They are a little better than noise contrast | section 3; table 1 | 28.6 to 29.4% against 31.2 to 32.3% | does not hold |  | not tested |
| Leaving out most of the frequent words is several times faster, and better | sections 2.3 and 3; table 1 | 1.8 to 2.4 times as fast; 5 false words from 29.0 to 27.5%, the tree from 28.9 to 30.5% | in part |  | not tested |
| It makes rare words better | section 2.3 | rarer half of the questions: 5 false words from 15.8 to 14.1%, the tree from 19.2 to 20.3% | in part |  | not tested |
| False words are best drawn by frequency to the power 3/4 | section 2.2 | 27.5% right, against 27.7% by plain frequency and 14.9% with even odds | in part |  | not tested |
| For phrases the tree is best, once frequent words are left out | section 4.1; table 3 | 3.5% right, against 2.2 and 0.9% with 15 and 5 false words | in part |  | not tested |
| Adding two words gives what they mean together | section 5; table 5 | the wanted word is among the nearest five of 18% of 38 sums, and of 0 and 0% of the words alone | in part |  | not tested |
| More text makes better words | section 4.1 | 5 false words: 2.0, 6.7, 15.6, 26.6; tree: 4.2, 11.2, 21.4, 29.9% right as the text doubles | holds |  | not tested |

## Use it

- **Your own text.** `numbered` takes a Parquet file with a column `text`. `learn(Way(), text)`
  gives a vector for each word, on your own processor.
- **Try a way of your own.** `Way(many=10, size=200, window=8)` changes what it says and nothing
  else.
- **With a short text,** try the tree as well, and do not leave out too much.
- **Cite the paper** for the ideas: Mikolov, Sutskever, Chen, Corrado and Dean, *Distributed
  Representations of Words and Phrases and their Compositionality*, NeurIPS 2013. Cite this notebook
  for the check. The questions are from the [authors' code](https://github.com/tmikolov/word2vec).

*Data: [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), the English articles of
November 2023, by its authors, under CC BY-SA 4.0.*
