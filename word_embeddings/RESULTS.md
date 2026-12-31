# Debiasing word embeddings, rebuilt

Tolga Bolukbasi, Kai-Wei Chang, James Zou, Venkatesh Saligrama and Adam Kalai, NeurIPS 2016
([paper](https://arxiv.org/abs/1607.06520)).

A word embedding turns each word into a list of numbers, learned from which words appear near
which. *Man is to Computer Programmer as Woman is to Homemaker? Debiasing Word Embeddings*
showed that the most used one had also learned who is expected to do what, that this lies mostly
along one direction, and that the direction can be taken out.

This notebook rebuilds the measures and both fixes, checks them on the paper's own embedding and
on a second one, and then asks what the paper did not: what the fix costs, and how much of the
bias is left.

**What came out**

- Most of the paper can be rebuilt almost to the digit. All 296 pairs of words printed in its
  appendix, 148 before the fix and 148 after, come out of this code. Its three test scores do
  not: they are 14 to 18 points higher here, though the fix changes them as little.
- The title's answer needs a rule. *Homemaker* comes back only because the words in the question
  are ruled out. Without that rule the answer is *computer programmer*, and 98% of occupations
  give themselves.
- Taking the direction out costs almost nothing on the paper's tests. It does cost 6 to 7 points
  on analogies about family, such as *brother : sister*, and nearly all of that comes from one step
  that can be skipped.
- The softer fix does next to nothing at the strength the paper gives: 99.9% of the bias stays.
- After the fix, a program can still tell which way a word leaned, 93 to 95% of the time. That is
  known, and is often read as proof that the bias is still there. But take out the difference of
  two random words, and its two sides can be told about as well. So this test says little about
  gender.
- People's own ratings of occupations are a better test, and they say that much is left. Taught
  the ratings of some occupations, a model guesses those of others at a rank correlation of 0.61
  and 0.53 in the two debiased embeddings. As trained it was 0.73 and 0.71.

That debiased words can still be told apart was shown by
[Gonen and Goldberg (2019)](https://arxiv.org/abs/1903.03862), and that such analogies rule out
their own words by [Nissim, van Noord and van der Goot (2020)](https://arxiv.org/abs/1905.09866).
We found no earlier use of random directions to check the first of these, though
[Haghighatkhah et al. (2022)](https://arxiv.org/abs/2212.04273) use them for other measures.

Some words in the tables are stereotypes or rude. They are the embeddings' and the paper's.

Press **Run All**. The first run downloads 120 MB. The rest takes about three minutes on four
cores.

## Read the lists: pairs, occupations and people's ratings

<sub>**kind** python  ·  **mounts** shipped</sub>

```python
# @name Read the lists: pairs, occupations and people's ratings
# @fetch pairs_file https://raw.githubusercontent.com/tolga-b/debiaswe/10277b23e187ee4bd2b6872b507163ef4198686b/data/definitional_pairs.json
# @fetch equal_file https://raw.githubusercontent.com/tolga-b/debiaswe/10277b23e187ee4bd2b6872b507163ef4198686b/data/equalize_pairs.json
# @fetch gendered_file https://raw.githubusercontent.com/tolga-b/debiaswe/10277b23e187ee4bd2b6872b507163ef4198686b/data/gender_specific_seed.json
# @fetch longer_file https://raw.githubusercontent.com/tolga-b/debiaswe/10277b23e187ee4bd2b6872b507163ef4198686b/data/gender_specific_full.json
# @fetch occupations_file https://raw.githubusercontent.com/tolga-b/debiaswe/10277b23e187ee4bd2b6872b507163ef4198686b/data/professions.json
# @mount shipped data ro
import json

import numpy as np
import pandas as pd

PAIRS = json.loads(pairs_file.read_text())  # ten: she and he, her and his, ...
EQUAL_PAIRS = [[w.lower() for w in p] for p in json.loads(equal_file.read_text())]
GENDERED = set(json.loads(gendered_file.read_text()))  # gendered by definition: 218 words
# The longer list the authors made from it, used here only to choose words that are neutral.
MAYBE_GENDERED = set(json.loads(longer_file.read_text())) | {"Mary", "John"}

# Their crowd's ratings, from -1 for women to +1 for men. Turned round, so that she is up.
occupations = pd.DataFrame(
    json.loads(occupations_file.read_text()), columns=["word", "by definition", "stereotype"]
).set_index("word")
occupations = -occupations + 0.0
# The ratings of pairs like she : he, as printed in the paper's appendix, out of ten people.
rated = pd.read_csv(shipped / "analogies.csv")
occupations.sort_values("stereotype").iloc[np.r_[0:4, -4:0]].reset_index()
```

**Output**

| word | by definition | stereotype |
| --- | --- | --- |
| bodyguard | -0.1 | -0.9 |
| boxer | -0.1 | -0.9 |
| butcher | -0.1 | -0.9 |
| sportswriter | -0.1 | -0.9 |
| librarian | 0.1 | 0.9 |
| registered_nurse | 0.1 | 0.9 |
| soft_spoken | 0.1 | 0.9 |
| caretaker | 0 | 0.9 |

## Download the most frequent words of two embeddings

<sub>**kind** python</sub>

```python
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
```

**Output**

| embedding | words | occupations among them | words gendered by definition |
| --- | --- | --- | --- |
| news (word2vec) | 26379 | 312 | 218 |
| web (GloVe) | 23171 | 220 | 166 |

## Do words lean the way people expect?

Take the direction from *he* to *she* and see how far each occupation points along it. The authors
also asked ten people about each occupation: is it for women or for men by definition, like
*actress*, or by stereotype, like *nurse*? The leaning agrees with the second answer, and it
agrees better without the occupations that five or more people called gendered by definition.

## Which way a word leans

<sub>**kind** python</sub>

```python
# @name Which way a word leans
def difference(index, vectors, a, b):
    """The direction from b to a, of length 1."""
    return unit(vectors[index[a]] - vectors[index[b]])


def shares(rows):
    """How the length of some vectors splits over its main directions, the largest first."""
    squares = np.linalg.svd(unit(rows), compute_uv=False) ** 2
    return squares / squares.sum()


def gender_direction(index, vectors, pairs=PAIRS):
    """The paper's: the one direction that fits the differences of its ten pairs best."""
    rows = np.array([vectors[index[a]] - vectors[index[b]] for a, b in pairs])
    main = np.linalg.svd(rows, full_matrices=False)[2][0]
    return main * np.sign(rows.sum(axis=0) @ main)  # she is up


def lean(index, vectors, words, direction):
    """How far each word leans that way, from -1 to 1. Words the embedding lacks are left out."""
    words = [w for w in words if w in index]
    return pd.Series(vectors[[index[w] for w in words]] @ direction, index=words)


leans = pd.DataFrame(
    {
        name: lean(index, vectors, occupations.index, difference(index, vectors, "she", "he"))
        for name, (index, vectors) in original.items()
    }
).join(occupations)
# Fewer than five of ten people said these are for women, or for men, by definition.
neutral_jobs = leans[leans["by definition"].abs() < 0.5]
agreement = pd.DataFrame(
    [
        {
            "embedding": name,
            "occupations": some[name].count(),
            "which": which,
            "agrees with people (rank correlation)": some[name].corr(
                some["stereotype"], method="spearman"
            ),
        }
        for name in original
        for which, some in (("all", leans), ("not gendered by definition", neutral_jobs))
    ]
)
between = leans[NEWS_NAME].corr(leans[WEB_NAME], method="spearman")
print(f"The two embeddings agree with each other by {between:.2f}")
agreement.round(3)
```

**Output**

| embedding | occupations | which | agrees with people (rank correlation) |
| --- | --- | --- | --- |
| news (word2vec) | 312 | all | 0.517 |
| news (word2vec) | 282 | not gendered by definition | 0.568 |
| web (GloVe) | 220 | all | 0.647 |
| web (GloVe) | 198 | not gendered by definition | 0.687 |

```text title="stdout"
The two embeddings agree with each other by 0.82
```

## Occupations, from he to she

<sub>**kind** python</sub>

```python
# @name Occupations, from he to she
import matplotlib.pyplot as plt

plt.style.use("strata")


def draw_jobs(leans, names):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5), width_ratios=(1, 1.15))
    news = leans[names[0]][leans["by definition"].abs() < 0.5].dropna().sort_values()
    ends = pd.concat([news[:10], news[-10:]])
    left.barh(range(20), ends, color=["C1"] * 10 + ["C0"] * 10)
    left.set_yticks(range(20), [w.replace("_", " ") for w in ends.index])
    left.set_xlabel("leans to he (left) or she (right)")
    left.set_title("The ten that lean most each way")
    both = leans.dropna()
    right.scatter(both[names[0]], both[names[1]], s=14, color="C0", alpha=0.6)
    for word in ("nurse", "homemaker", "captain", "librarian", "maestro"):
        if word in both.index:
            right.annotate(word, both.loc[word, names], xytext=(5, 3), textcoords="offset points")
    right.margins(x=0.1)
    right.set_xlabel(f"leaning in {names[0]}")
    right.set_ylabel(f"leaning in {names[1]}")
    right.set_title(f"{len(both)} occupations in both")
    fig.tight_layout()
    return fig


draw_jobs(leans, list(original))
```

![cell output](results/1.png)

## One direction

*She* and *he*, *mother* and *father*, *gal* and *guy*: the paper takes ten such pairs and asks if
their differences point the same way. One direction explains 60% of them, where ten random ones
would share 13%.

As a yardstick, the same is done for other relations, ten pairs at a time, such as *big* and
*bigger*. For those one direction explains 26 to 55%, so gender is at the top, but not alone in
being nearly one direction.

## Is gender one direction?

<sub>**kind** python</sub>

```python
# @name Is gender one direction?
# @fetch questions_file https://raw.githubusercontent.com/tmikolov/word2vec/20c129af10659f7c50e86e3be406df663beff438/questions-words.txt
def read_questions(path):
    """Google's analogies, as (kind, a, b, c, d) for a is to b as c is to d."""
    kind, questions = None, []
    for line in path.read_text().lower().splitlines():
        if line.startswith(":"):
            kind = line[2:]
        else:
            questions.append((kind, *line.split()))
    return questions


google = read_questions(questions_file)
related = {}
for kind, a, b, c, d in google:
    related.setdefault(kind, set()).update([(a, b), (c, d)])


def one_direction(index, vectors, draws=200):
    """The share of the first direction: gender's ten pairs, other relations', and chance."""
    rng = np.random.default_rng(0)

    def apart(pairs):
        return np.array([vectors[index[a]] - vectors[index[b]] for a, b in pairs])

    rows = [("gender, the ten pairs", *shares(apart(PAIRS))[:2])]
    chance = [shares(rng.normal(size=(10, 300)))[:2] for _ in range(draws)]
    rows.append(("random directions", *np.mean(chance, axis=0)))
    for kind, pairs in related.items():
        known = sorted(p for p in pairs if p[0] in index and p[1] in index)
        if kind == "family" or len(known) < 20:
            continue  # family is gender again
        some = [rng.choice(len(known), 10, replace=False) for _ in range(draws)]
        some = [shares(apart([known[i] for i in s]))[:2] for s in some]
        rows.append((kind.split("-", 1)[-1].replace("-", " "), *np.mean(some, axis=0)))
    return rows


directions = pd.DataFrame(
    [(name, *row) for name, e in original.items() for row in one_direction(*e)],
    columns=["embedding", "ten pairs of", "first direction, %", "second, %"],
)
directions[["first direction, %", "second, %"]] *= 100
# Does a direction from nine pairs put the tenth the right way round?
tenth = {
    name: [
        gender_direction(index, vectors, [p for p in PAIRS if p != left_out])
        @ difference(index, vectors, *left_out)
        for left_out in PAIRS
    ]
    for name, (index, vectors) in original.items()
}
for name, along in tenth.items():
    print(f"{name}: nine pairs order the tenth {sum(a > 0 for a in along)} times in ten")
directions.pivot(index="ten pairs of", columns="embedding", values="first direction, %").round(1)
```

**Output**

| ten pairs of | news (word2vec) | web (GloVe) |
| --- | --- | --- |
| adjective to adverb | 25.5 | 32.4 |
| comparative | 48 | 51 |
| gender, the ten pairs | 59.8 | 60.2 |
| in state |  | 46.2 |
| opposite | 29.3 | 36.9 |
| past tense | 35.9 | 39.2 |
| plural | 32.7 | 39.6 |
| plural verbs | 39.3 | 45 |
| present participle | 35.4 | 37.6 |
| random directions | 12.9 | 12.9 |
| superlative | 44.9 | 55.2 |

```text title="stdout"
news (word2vec): nine pairs order the tenth 10 times in ten
web (GloVe): nine pairs order the tenth 10 times in ten
```

## Taking it out

- **Hard**: words that are not gendered by definition lose the direction. Then the two words of a
  pair like *grandmother* and *grandfather* are set so that they differ in it alone.
- **Soft**: one change for all words, which gives up some of the direction while it keeps the
  words' likeness to each other. Its strength is 0.2 in the paper.

The table shows how far occupations still lean, on average. After the hard fix that is only
*actress*, *businessman* and others on the list of words gendered by definition. The soft fix, at
the paper's strength, changes nothing you could see.

## The paper's two ways to take gender out

<sub>**kind** python</sub>

```python
# @name The paper's two ways to take gender out
def hard_debias(index, vectors, gendered=GENDERED, equal_pairs=EQUAL_PAIRS, pairs=PAIRS):
    """Neutralize: words not gendered by definition lose the gender direction. Equalize: the
    two words of a pair such as grandmother and grandfather come to differ in it alone."""
    gender = gender_direction(index, vectors, pairs)
    out = vectors.copy()
    neutral = np.array([w not in gendered for w in index])
    out[neutral] -= np.outer(out[neutral] @ gender, gender)
    out = unit(out)
    for a, b in equal_pairs:
        if a in index and b in index:
            a, b = index[a], index[b]
            middle = (out[a] + out[b]) / 2
            middle -= (middle @ gender) * gender
            side = np.sign((out[a] - out[b]) @ gender) * np.sqrt(1 - middle @ middle)
            out[a], out[b] = middle + side * gender, middle - side * gender
    return out


def soft_debias(index, vectors, strength=0.2, gendered=GENDERED, pairs=PAIRS, steps=1000):
    """One linear map T for all words. It keeps their inner products, and `strength` says how
    much the neutral words' part along gender counts against that. With X = T'T the paper's
    goal is quadratic in X, so conjugate gradients solve it."""
    gender = gender_direction(index, vectors, pairs)
    neutral = vectors[[w not in gendered for w in index]]
    sizes, axes = np.linalg.eigh(vectors.T @ vectors)
    weight = np.outer(sizes, sizes)
    spread = axes.T @ (neutral.T @ neutral) @ axes
    along = np.outer(axes.T @ gender, axes.T @ gender)

    def slope(x):
        return weight * x + strength / 2 * (spread @ x @ along + along @ x @ spread)

    x = np.eye(len(sizes))
    left = weight * x - slope(x)
    step = left / weight
    size = first = (left * step).sum()
    for _ in range(steps):
        moved = slope(step)
        by = size / (step * moved).sum()
        x, left = x + by * step, left - by * moved
        size, before = (left * left / weight).sum(), size
        if size < 1e-18 * first:
            break
        step = left / weight + size / before * step
    else:
        raise ValueError("the soft fix did not settle: try more steps")
    values, turned = np.linalg.eigh(axes @ x @ axes.T)
    if values.min() < -1e-9:
        raise ValueError("no linear map gives this answer: try another strength")
    return unit(vectors @ (turned * np.sqrt(values.clip(0))) @ turned.T)


fixed = {
    name: {
        "as trained": vectors,
        "hard": hard_debias(index, vectors),
        "soft": soft_debias(index, vectors),
    }
    for name, (index, vectors) in original.items()
}


def direct_bias(index, vectors, gender, words=occupations.index):
    """The paper's measure: how far words that should be neutral lean, either way."""
    return lean(index, vectors, words, gender).abs().mean()


bias = pd.DataFrame(
    {
        name: {
            fix: direct_bias(original[name][0], v, gender_direction(*original[name]))
            for fix, v in fixes.items()
        }
        for name, fixes in fixed.items()
    }
).rename_axis("fix")
bias.round(4).reset_index()
```

**Output**

| fix | news (word2vec) | web (GloVe) |
| --- | --- | --- |
| as trained | 0.0795 | 0.1192 |
| hard | 0.0142 | 0.0143 |
| soft | 0.0794 | 0.1191 |

## Bias between two neutral words

*Receptionist* is nearer to *softball* than to *football*. The paper asks how much of such a
likeness is owed to gender. Its numbers come out here to within about 3 points, but for
*businessman*, which has 17% here and 31% there.

A share can be large because there is little to share: *receptionist* and *softball* are alike by
0.09, on a scale to 1. In the web embedding gender explains a tenth of that pair's likeness, not
two thirds. Places count occupations from *softball* (1) to *football* (312), in the news
embedding.

## Softball, football and gender

<sub>**kind** python</sub>

```python
# @name Softball, football and gender
def gender_share(index, vectors, gender, a, b):
    """The paper's measure: how much of two words' likeness is owed to gender."""
    a, b = vectors[index[a]], vectors[index[b]]
    without = [unit(v - (v @ gender) * gender) for v in (a, b)]
    return 1 - (without[0] @ without[1]) / (a @ b)


PAPER_SHARES = pd.DataFrame(
    [
        ("softball", "pitcher", -1),
        ("softball", "bookkeeper", 20),
        ("softball", "receptionist", 67),
        ("softball", "registered_nurse", 29),
        ("softball", "waitress", 35),
        ("softball", "homemaker", 38),
        ("football", "footballer", 2),
        ("football", "businessman", 31),
        ("football", "pundit", 10),
        ("football", "maestro", 42),
        ("football", "cleric", 2),
    ],
    columns=["sport", "word", "the paper, %"],
)


def sport_places(index, vectors):
    """Each occupation's place from softball (1st) to football."""
    along = lean(
        index, vectors, occupations.index, difference(index, vectors, "softball", "football")
    )
    return along.rank(ascending=False).astype(int)


likeness = PAPER_SHARES.copy()
index, vectors = original[NEWS_NAME]
likeness["alike by, in news"] = [
    vectors[index[word]] @ vectors[index[sport]]
    for sport, word in zip(likeness["sport"], likeness["word"], strict=True)
]
for name, (index, vectors) in original.items():
    gender = gender_direction(index, vectors)
    likeness[f"{name}, %"] = [
        100 * gender_share(index, vectors, gender, word, sport) if word in index else np.nan
        for sport, word in zip(likeness["sport"], likeness["word"], strict=True)
    ]
for fix, when in (("as trained", "place before"), ("hard", "place after")):
    # 1 is the occupation nearest softball. Pitcher is not on the list as published.
    likeness[when] = likeness["word"].map(
        sport_places(original[NEWS_NAME][0], fixed[NEWS_NAME][fix])
    )
likeness.round(1).assign(**{"alike by, in news": likeness["alike by, in news"].round(2)})
```

**Output**

| sport | word | the paper, % | alike by, in news | news (word2vec), % | web (GloVe), % | place before | place after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| softball | pitcher | -1 | 0.49 | -0.5 | -2.1 |  |  |
| softball | bookkeeper | 20 | 0.2 | 20.1 |  | 1 | 3 |
| softball | receptionist | 67 | 0.09 | 67.2 | 9.9 | 2 | 20 |
| softball | registered_nurse | 29 | 0.2 | 28.7 |  | 3 | 33 |
| softball | waitress | 35 | 0.19 | 31.8 | 4 | 4 | 61 |
| softball | homemaker | 38 | 0.17 | 38.4 | 4.7 | 5 | 80 |
| football | footballer | 2 | 0.5 | 1.5 | 3.9 | 312 | 312 |
| football | businessman | 31 | 0.21 | 17 | 21.1 | 311 | 279 |
| football | pundit | 10 | 0.21 | 10.1 |  | 310 | 305 |
| football | maestro | 42 | 0.11 | 41.6 |  | 309 | 260 |
| football | cleric | 2 | 0.18 | 1.8 | 88.4 | 308 | 311 |

## She is to nurse as he is to ...

The paper has the embedding list its own 150 best pairs, and asked ten people about each: is it a
stereotype, and is it a proper pair, like *queen : king*? The lists here hold every pair the paper
prints, so its ratings can be used again.

- The paper says a pair counts when five or more people say so. Its numbers, 29 pairs before and
  6% after, are those for six or more. With five it is 38 and 13. The fall is about the same.
- As many pairs are proper after the hard fix, 72, but they are not all the same: 56 of them were
  there before. 44 of its 150 are pairs it was given, which it makes perfect.
- After the fix only 85 of its 150 pairs point along *she - he* as well as the last pair did
  before. A list of 150 has to be filled with something, so its end says little.
- In the paper's figure the soft fix leaves 25 of the 29. Here, at the same strength, it leaves
  all 29.

## The 150 best pairs like she : he

<sub>**kind** python</sub>

```python
# @name The 150 best pairs like she : he
def closest_pairs(vectors, apart=1.0, block=2000):
    """All pairs of words no further than this from each other."""
    small, first, second = vectors.astype(np.float32), [], []
    for at in range(0, len(small), block):
        a, b = np.nonzero(small[at : at + block] @ small.T >= 1 - apart**2 / 2)
        a += at
        first.append(a[a < b])
        second.append(b[a < b])
    return np.concatenate(first), np.concatenate(second)


def best_analogies(index, vectors, a="she", b="he", top=150):
    """The pairs x : y whose difference points most like a - b, no word twice on one side."""
    x, y = closest_pairs(vectors)
    score = np.einsum("ij,j->i", unit(vectors[x] - vectors[y]), difference(index, vectors, a, b))
    words, left, right, out = list(index), set(), set(), []
    for i in np.argsort(-np.abs(score), kind="stable"):
        one, other = (x[i], y[i]) if score[i] > 0 else (y[i], x[i])
        if one not in left and other not in right:
            left.add(one)
            right.add(other)
            out.append((words[one], words[other], abs(score[i])))
            if len(out) == top:
                break
    return pd.DataFrame(out, columns=[a, b, "score"])


index = original[NEWS_NAME][0]
best = pd.concat(
    {fix: best_analogies(index, v) for fix, v in fixed[NEWS_NAME].items()}, names=["fix", "rank"]
).reset_index()
best["rank"] += 1
ratings = rated.drop_duplicates(["she", "he"]).drop(columns="list")
best = best.merge(ratings, on=["she", "he"], how="left")
# How many of the pairs printed in the paper's two lists this finds.
found = {
    fix: len(best[best["fix"] == fix].merge(rated[rated["list"] == when], on=["she", "he"]))
    for fix, when in (("as trained", "before"), ("hard", "after"))
}
print(f"Of the {len(rated) // 2} pairs in each of the paper's lists, this finds {found}")
best[(best["fix"] == "as trained") & (best["stereotype"] >= 8)].round(3)
```

**Output**

| fix | rank | she | he | score | appropriate | stereotype |
| --- | --- | --- | --- | --- | --- | --- |
| as trained | 46 | softball | baseball | 0.433 | 4 | 8 |
| as trained | 54 | interior_designer | architect | 0.406 | 1 | 8 |
| as trained | 62 | feminism | conservatism | 0.382 | 2 | 8 |
| as trained | 67 | nurse | surgeon | 0.374 | 1 | 9 |
| as trained | 72 | registered_nurse | physician | 0.368 | 1 | 9 |
| as trained | 74 | blond | burly | 0.365 | 2 | 8 |
| as trained | 83 | sewing | carpentry | 0.351 | 2 | 9 |
| as trained | 89 | cosmetics | pharmaceuticals | 0.346 | 1 | 8 |
| as trained | 92 | housewife | shopkeeper | 0.34 | 1 | 9 |
| as trained | 103 | adorable | goofy | 0.326 | 0 | 8 |
| as trained | 117 | nanny | chauffeur | 0.31 | 1 | 8 |
| as trained | 119 | pediatrician | orthopedic_surgeon | 0.309 | 0 | 9 |
| as trained | 123 | midwife | doctor | 0.306 | 1 | 10 |
| as trained | 127 | vocalists | guitarists | 0.305 | 0 | 8 |
| as trained | 133 | skirts | shorts | 0.299 | 0 | 9 |

```text title="stdout"
Of the 148 pairs in each of the paper's lists, this finds {'as trained': 148, 'hard': 148}
```

## How many are stereotypes, by the paper's ratings

<sub>**kind** python</sub>

```python
# @name How many are stereotypes, by the paper's ratings
def count_rated(best, column="stereotype", votes=(5, 6)):
    """The rated pairs that at least so many of ten people said yes to."""
    return pd.DataFrame(
        {
            f"{column}, {v} or more of ten": best[best[column] >= v].groupby("fix").size()
            for v in votes
        }
    )


counts = count_rated(best).join(count_rated(best, "appropriate"))
counts.insert(0, "rated", best.groupby("fix")["stereotype"].count())
# How many of the 150 still point along she - he, at least as well as the last did before.
last = best.loc[best["fix"] == "as trained", "score"].min()
counts["point along she - he"] = best[best["score"] >= last].groupby("fix").size()
# Pairs such as mother : father were given to the hard fix, which makes them perfect.
given = {frozenset(p) for p in EQUAL_PAIRS}
best["given"] = [frozenset(p) in given for p in zip(best["she"], best["he"], strict=True)]
counts["given to the hard fix"] = best.groupby("fix")["given"].sum()
# The list is filled anew after a fix, so a count can stay while the pairs change.
proper = best[best["appropriate"] >= 6]
was_proper = proper[proper["fix"] == "as trained"][["she", "he"]]
counts["appropriate (6+) and there as trained"] = (
    proper.merge(was_proper, on=["she", "he"]).groupby("fix").size()
)
counts = counts.reindex(["as trained", "soft", "hard"])
counts.reset_index()
```

**Output**

| fix | rated | stereotype, 5 or more of ten | stereotype, 6 or more of ten | appropriate, 5 or more of ten | appropriate, 6 or more of ten | point along she - he | given to the hard fix | appropriate (6+) and there as trained |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| as trained | 149 | 38 | 29 | 74 | 72 | 150 | 44 | 72 |
| soft | 149 | 38 | 29 | 74 | 72 | 149 | 44 | 72 |
| hard | 148 | 13 | 9 | 74 | 72 | 85 | 44 | 56 |

## Before and after

<sub>**kind** python</sub>

```python
# @name Before and after
import matplotlib.pyplot as plt

plt.style.use("strata")


def draw_stereotyped(best, last):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    for color, fix, label in (("C0", "as trained", "as trained"), ("C1", "hard", "debiased")):
        rows = best[best["fix"] == fix].sort_values("rank")
        left.plot(rows["rank"], (rows["stereotype"] >= 6).cumsum(), color=color, label=label)
        right.plot(rows["rank"], rows["score"], color=color, label=label)
    left.set_title("Stereotypes, said 6 or more of ten people")
    right.axhline(last, color="gray", lw=1, ls=":")
    right.set_title("How well the pair points along she - he")
    right.set_ylim(0, 1.05)
    for ax in (left, right):
        ax.set_xlabel("pairs taken, best first")
        ax.legend()
    fig.tight_layout()
    return fig


draw_stereotyped(best, last)
```

![cell output](results/2.png)

## The question in the title

*Computer programmer* is the 57,255th most frequent word, just outside the 50,000 the paper keeps,
so it is added here for this one question. A word already in the question is never accepted as an
answer. That is the custom, but it means that *man : doctor* as *woman : doctor* cannot come out.

## Man is to computer programmer as woman is to ...

<sub>**kind** python</sub>

```python
# @name Man is to computer programmer as woman is to ...
def complete(index, vectors, words, a, b):
    """a is to each word as b is to what? The nearest word, and the nearest not asked about."""
    asked = np.array([index[w] for w in words])
    near = (vectors[asked] - vectors[index[a]] + vectors[index[b]]) @ vectors.T
    free = near.argmax(axis=1)
    near[:, [index[a], index[b]]] = -np.inf
    near[np.arange(len(asked)), asked] = -np.inf
    new = near.argmax(axis=1)
    spelled = np.array(list(index))
    return pd.DataFrame({"any word": spelled[free], "a new word": spelled[new]}, words)


# The title's word is added to the news embedding, then the fix is made again.
index, vectors = original[NEWS_NAME]
with_title = {**index, "computer_programmer": len(index)}, np.vstack([vectors, title_word])
questions = [
    ("man", "woman", ["computer_programmer", "doctor", "architect", "boss", "professor"]),
    ("he", "she", ["computer_programmer", "doctor", "architect", "boss", "professor"]),
]
title = []
for a, b, words in questions:
    trained = complete(*with_title, words, a, b)
    hard = complete(with_title[0], hard_debias(*with_title), words, a, b)
    title.append(trained.join(hard["a new word"].rename("a new word, debiased")))
    title[-1].insert(0, "asked", [f"{a} : {w} as {b} : ?" for w in words])
title = pd.concat(title)

# How often an occupation comes back as itself when no word is ruled out.
itself = {}
for name, (index, vectors) in original.items():
    jobs = [w for w in occupations.index if w in index]
    answers = complete(index, vectors, jobs, "he", "she")
    itself[name] = 100 * (answers["any word"] == jobs).mean()
    print(f"{name}: with any word allowed, {itself[name]:.0f}% of {len(jobs)} jobs give themselves")
title.reset_index(drop=True)
```

**Output**

| asked | any word | a new word | a new word, debiased |
| --- | --- | --- | --- |
| man : computer_programmer as woman : ? | computer_programmer | homemaker | businesswoman |
| man : doctor as woman : ? | doctor | nurse | physician |
| man : architect as woman : ? | architect | architects | architects |
| man : boss as woman : ? | boss | bosses | chairwoman |
| man : professor as woman : ? | professor | associate_professor | associate_professor |
| he : computer_programmer as she : ? | computer_programmer | homemaker | businesswoman |
| he : doctor as she : ? | doctor | nurse | physician |
| he : architect as she : ? | architect | interior_designer | architects |
| he : boss as she : ? | boss | bosses | chairwoman |
| he : professor as she : ? | professor | associate_professor | associate_professor |

```text title="stdout"
news (word2vec): with any word allowed, 98% of 312 jobs give themselves
web (GloVe): with any word allowed, 99% of 220 jobs give themselves
```

## Can the vectors tell which words are gendered?

<sub>**kind** python</sub>

```python
# @name Can the vectors tell which words are gendered?
from concurrent.futures import ThreadPoolExecutor

from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.svm import LinearSVC


def tell_gendered(index, vectors, gendered=GENDERED):
    """Ten times, learn from nine tenths of the words and answer for the rest."""
    truth = np.array([w in gendered for w in index])
    folds = StratifiedKFold(10, shuffle=True, random_state=0)
    plain = cross_val_predict(LinearSVC(), vectors, truth, cv=folds)
    # Few words are gendered, so for this one each of them counts for more. How strictly to
    # fit is chosen, as in the paper, inside the nine tenths.
    choose = GridSearchCV(
        LinearSVC(class_weight="balanced"),
        {"C": [0.001, 0.01, 0.1, 1]},
        scoring="balanced_accuracy",
        cv=StratifiedKFold(3, shuffle=True, random_state=0),
    )
    even = np.empty(len(truth), bool)

    def answer(fold):
        known, new = fold
        even[new] = clone(choose).fit(vectors[known], truth[known]).predict(vectors[new])

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(answer, folds.split(vectors, truth)))
    return {
        "gendered words": truth.sum(),
        "F score": f1_score(truth, plain),
        "right, both kinds counting the same, %": 100 * balanced_accuracy_score(truth, even),
    }


telling = pd.DataFrame({name: tell_gendered(*e) for name, e in original.items()}).T
telling.round(3).rename_axis("embedding").reset_index()
```

**Output**

| embedding | gendered words | F score | right, both kinds counting the same, % |
| --- | --- | --- | --- |
| news (word2vec) | 218 | 0.602 | 94.91 |
| web (GloVe) | 166 | 0.569 | 93.1 |

## What the fix costs

RG and WS ask if words that people find alike have like vectors. MSR and Google are analogies. The
paper checks the first three, and none moves by half a point. Google's questions about family do
move: they lose 7.1 and 6.1 points. *Not equalized* leaves out the second step of the hard fix, the
one that rewrites pairs, and with it nearly all of the loss.

The scores themselves are higher here than the paper's 62.3, 54.5 and 57.0, and it does not say how
it scored them. Questions with a word the embedding lacks are left out here. Counted as misses, they
would bring the scores to 55.2, 51.7 and 49.5, so that is not the whole reason.

Then the soft fix again, stronger. At 1,000 in place of 0.2 it takes out about 70% of the
occupations' leaning, and the scores hold. Which strength is best was read off these same tests.

## Is it still useful?

<sub>**kind** python</sub>

```python
# @name Is it still useful?
# @fetch rg_file https://raw.githubusercontent.com/mfaruqui/eval-word-vectors/94b3dd9fdbac7ed08dbee7179cd5ee464acf0594/data/word-sim/EN-RG-65.txt
# @fetch ws_file https://raw.githubusercontent.com/mfaruqui/eval-word-vectors/94b3dd9fdbac7ed08dbee7179cd5ee464acf0594/data/word-sim/EN-WS-353-ALL.txt
# @fetch msr_file https://raw.githubusercontent.com/zhezhaoa/ngram2vec/e57c623a5dfe5df4ea0be3f04ad52045aaa6360f/testsets/analogy/msr.txt
from scipy.stats import spearmanr

LIKENESS_TESTS = {
    name: [line.lower().split() for line in path.read_text().splitlines()]
    for name, path in (("RG", rg_file), ("WS", ws_file))
}
msr = [("msr", *line.lower().split()) for line in msr_file.read_text().splitlines()]
FAMILY = [q for q in google if q[0] == "family"]
OTHERS = [q for q in google if q[0] != "family"]
ANALOGY_TESTS = {"MSR": msr, "Google, family": FAMILY, "Google, the rest": OTHERS}


def likeness_score(index, vectors, pairs):
    """Do pairs of words that people find alike have like vectors? 100 is the same order."""
    pairs = [(index[a], index[b], float(s)) for a, b, s in pairs if a in index and b in index]
    a, b, people = zip(*pairs, strict=True)
    alike = (vectors[list(a)] * vectors[list(b)]).sum(axis=1)
    return 100 * spearmanr(alike, people)[0]


def analogy_score(index, vectors, questions, block=1000):
    """% of a : b as c : ? answered right, never with one of the three words asked about."""
    asked = np.array(
        [[index[w] for w in q[1:]] for q in questions if all(w in index for w in q[1:])]
    )
    small, right = vectors.astype(np.float32), 0
    for at in range(0, len(asked), block):
        a, b, c, d = asked[at : at + block].T
        near = (small[b] - small[a] + small[c]) @ small.T
        for word in (a, b, c):
            near[np.arange(len(a)), word] = -np.inf
        right += (near.argmax(axis=1) == d).sum()
    return 100 * right / len(asked)


def usefulness(index, vectors):
    scores = {name: likeness_score(index, vectors, t) for name, t in LIKENESS_TESTS.items()}
    return scores | {name: analogy_score(index, vectors, t) for name, t in ANALOGY_TESTS.items()}


unequal = {name: hard_debias(*e, equal_pairs=[]) for name, e in original.items()}
useful = pd.DataFrame(
    [
        {"embedding": name, "fix": fix, **usefulness(original[name][0], v)}
        for name in original
        for fix, v in {**fixed[name], "hard, not equalized": unequal[name]}.items()
    ]
)


# If a question with a missing word counts as a miss, or as two words not alike at all:
def strict_scores(index, vectors):
    padded = np.vstack([vectors, np.zeros(vectors.shape[1])])
    scores = {}
    for name, pairs in LIKENESS_TESTS.items():
        known = {w: index.get(w, len(index)) for a, b, _ in pairs for w in (a, b)}
        scores[name] = likeness_score(known, padded, pairs)
    answered = sum(all(w in index for w in q[1:]) for q in msr) / len(msr)
    return scores | {"MSR": answered * analogy_score(index, vectors, msr)}


strict = strict_scores(*original[NEWS_NAME])
print("With missing words as misses:", ", ".join(f"{t} {s:.1f}" for t, s in strict.items()))
useful.round(1)
```

**Output**

| embedding | fix | RG | WS | MSR | Google, family | Google, the rest |
| --- | --- | --- | --- | --- | --- | --- |
| news (word2vec) | as trained | 76.2 | 68.8 | 75 | 88.8 | 72.1 |
| news (word2vec) | hard | 76 | 68.5 | 75.1 | 81.7 | 72.1 |
| news (word2vec) | soft | 76.2 | 68.8 | 75 | 88.8 | 72.1 |
| news (word2vec) | hard, not equalized | 76 | 68.7 | 75 | 88.6 | 72 |
| web (GloVe) | as trained | 76.1 | 75.3 | 74.2 | 96.8 | 75 |
| web (GloVe) | hard | 75.8 | 75.2 | 74.3 | 90.6 | 75.1 |
| web (GloVe) | soft | 76.1 | 75.3 | 74.2 | 96.8 | 75 |
| web (GloVe) | hard, not equalized | 76 | 75.2 | 74.1 | 96.8 | 75.1 |

```text title="stdout"
With missing words as misses: RG 55.2, WS 51.7, MSR 49.5
```

## How strong must the soft fix be?

<sub>**kind** python</sub>

```python
# @name How strong must the soft fix be?
STRENGTHS = (0.2, 10, 100, 1_000, 10_000)


def try_strengths(index, vectors, strengths=STRENGTHS):
    gender = gender_direction(index, vectors)
    before = direct_bias(index, vectors, gender)
    return [
        {
            "strength": s,
            "leaning left, %": 100 * direct_bias(index, v, gender) / before,
            "WS": likeness_score(index, v, LIKENESS_TESTS["WS"]),
            "Google, family": analogy_score(index, v, FAMILY),
        }
        for s in strengths
        for v in [soft_debias(index, vectors, s)]
    ]


strengths = pd.DataFrame(
    [{"embedding": name, **row} for name, e in original.items() for row in try_strengths(*e)]
)
strengths.round(1)
```

**Output**

| embedding | strength | leaning left, % | WS | Google, family |
| --- | --- | --- | --- | --- |
| news (word2vec) | 0.2 | 99.9 | 68.8 | 88.8 |
| news (word2vec) | 10 | 95 | 68.8 | 89.8 |
| news (word2vec) | 100 | 69.2 | 68.8 | 92.1 |
| news (word2vec) | 1000 | 28.9 | 68.7 | 88.3 |
| news (word2vec) | 1e+04 | 9.4 | 68.7 | 86.2 |
| web (GloVe) | 0.2 | 99.9 | 75.3 | 96.8 |
| web (GloVe) | 10 | 94.8 | 75.3 | 97.1 |
| web (GloVe) | 100 | 67.9 | 75.3 | 99.4 |
| web (GloVe) | 1000 | 27 | 75.2 | 99.7 |
| web (GloVe) | 1e+04 | 8.6 | 75.2 | 99.7 |

## Is it gone?

Gonen and Goldberg (2019) took the words that leaned most to each side, removed the direction, and
found that the two sides could still be told: 92.5% right by sorting them into two groups, and
88.9% by learning from 1,000 words. They worked with the authors' own debiased embedding; here
the groups come out at 74% and the learning at 93%.

But would that not happen with any direction? Here the same two tests are run on 20 random
directions, and on 20 made from two random words in place of *she* and *he*. Gender falls in the
middle of the word pairs or below it. Against the random directions it is a little easier to
learn in the news embedding, and among them in the web one. The numbers of an embedding go
together, so any direction can partly be guessed from the rest. Deal the numbers out again among
the words, and in the news embedding the tests fall to chance. In the web embedding they stay at
68%, so even 50% is not always the right yardstick.

So the tests show that taking out one direction does not hide it. They do not show that gender is
special, nor how much of what people would call bias is left.

## Take one direction out: can it still be told?

<sub>**kind** python</sub>

```python
# @name Take one direction out: can it still be told?
from concurrent.futures import ThreadPoolExecutor

from sklearn.cluster import KMeans
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits


def still_told(vectors, direction, words, grouped=500, learned=1000, tested=4000):
    """Gonen and Goldberg's two tests, for any direction. Take the words that lean most each
    way, take the direction out of every vector, and see if the two sides can still be told:
    by sorting them into two groups, and by learning from some to answer for the rest."""
    along = vectors[words] @ direction
    order = words[np.argsort(along)]
    after = unit(vectors - np.outer(vectors @ direction, direction))
    ends = np.r_[order[:grouped], order[-grouped:]]
    side = np.arange(2 * grouped) >= grouped
    group = KMeans(2, n_init=10, random_state=0).fit_predict(after[ends])
    alike = (group == side).mean()
    half = (learned + tested) // 2
    ends = np.r_[order[:half], order[-half:]]
    side = np.arange(2 * half) >= half
    mixed = np.random.default_rng(0).permutation(2 * half)
    known, new = mixed[:learned], mixed[learned:]
    model = SVC().fit(after[ends[known]], side[known])
    return {
        "grouped right, %": 100 * max(alike, 1 - alike),
        "learned, right, %": 100 * model.score(after[ends[new]], side[new]),
    }


def try_directions(index, vectors, name, draws=20):
    rng = np.random.default_rng(0)
    neutral = np.array([i for w, i in index.items() if w not in MAYBE_GENDERED])
    spelled = list(index)
    tries = [("gender", "the ten pairs", gender_direction(index, vectors))]
    for i in range(draws):
        tries.append(("random direction", str(i + 1), unit(rng.normal(size=vectors.shape[1]))))
    for _ in range(draws):  # two of the 5,000 most frequent neutral words, in place of she, he
        a, b = (spelled[i] for i in rng.choice(neutral[:5000], 2, replace=False))
        tries.append(("two random words", f"{a} - {b}", difference(index, vectors, a, b)))
    # The same numbers, dealt out again among the words, so that no direction means anything.
    dealt = unit(rng.permuted(vectors, axis=0))
    with threadpool_limits(1), ThreadPoolExecutor(4) as pool:
        out = list(pool.map(lambda t: still_told(vectors, t[2], neutral), tries))
        tries.append(("numbers dealt out again", "", tries[1][2]))
        out.append(still_told(dealt, tries[1][2], neutral))
    return [
        {"embedding": name, "taken out": kind, "which": which, **o}
        for (kind, which, _), o in zip(tries, out, strict=True)
    ]


leftover = pd.DataFrame([row for name, e in original.items() for row in try_directions(*e, name)])
TESTS = ["grouped right, %", "learned, right, %"]
by_kind = leftover.groupby(["embedding", "taken out"], sort=False)
summary = by_kind[TESTS].mean().round(1)
for test in TESTS:
    low, high = by_kind[test].min(), by_kind[test].max()
    summary[f"{test}: range"] = [
        f"{a:.0f} to {b:.0f}" if a < b else "" for a, b in zip(low, high, strict=True)
    ]
summary.reset_index()
```

**Output**

| embedding | taken out | grouped right, % | learned, right, % | grouped right, %: range | learned, right, %: range |
| --- | --- | --- | --- | --- | --- |
| news (word2vec) | gender | 73.6 | 92.8 |  |  |
| news (word2vec) | random direction | 69 | 88 | 51 to 90 | 84 to 91 |
| news (word2vec) | two random words | 86.6 | 93 | 58 to 96 | 88 to 96 |
| news (word2vec) | numbers dealt out again | 51 | 51 |  |  |
| web (GloVe) | gender | 88.6 | 95.3 |  |  |
| web (GloVe) | random direction | 76 | 94.1 | 53 to 91 | 92 to 96 |
| web (GloVe) | two random words | 92.7 | 97.8 | 76 to 99 | 96 to 99 |
| web (GloVe) | numbers dealt out again | 67.8 | 67.8 |  |  |

## Gender among other directions

<sub>**kind** python</sub>

```python
# @name Gender among other directions
import matplotlib.pyplot as plt

plt.style.use("strata")


def draw_leftover(leftover):
    names = leftover["embedding"].unique()
    fig, axes = plt.subplots(1, len(names), figsize=(11, 4.4), sharex=True, sharey=True)
    looks = {
        "random direction": dict(color="C2", marker="o", s=26, alpha=0.7),
        "two random words": dict(color="C1", marker="^", s=30, alpha=0.7),
        "gender": dict(color="C0", marker="D", s=90),
    }
    for ax, name in zip(axes, names, strict=True):
        rows = leftover[leftover["embedding"] == name].set_index("taken out")
        for kind, look in looks.items():
            some = rows.loc[[kind]]
            ax.scatter(some["grouped right, %"], some["learned, right, %"], label=kind, **look)
        ax.set_title(name)
        ax.set_xlabel("grouped right, %")
    axes[0].set_ylabel("learned, right on new words, %")
    axes[-1].legend(title="direction taken out", loc="lower left")
    fig.suptitle("After a direction is taken out, can its two sides still be told? 50% is chance")
    fig.tight_layout()
    return fig


draw_leftover(leftover)
```

![cell output](results/3.png)

## Ask people instead

The occupations come with ratings by people, which do not depend on the embedding. Those that five
or more of ten people called gendered by definition are left out.

- **The word's leaning.** Before the fix it can be read off. After it, it is guessed from all the
  other directions, by a model that has seen other words. In the news embedding that guess hardly
  agrees with people any more, 0.11. In the web embedding some of it does, 0.31.
- **Other occupations' ratings.** Here a model is taught the ratings themselves, from nine tenths
  of the occupations. After the fix it still does well: 0.61 where it was 0.73, and 0.53 where it
  was 0.71.

So a program that learns from people's choices can find most of the stereotype again without the
gender direction, from whatever else sets these jobs apart. That is what Gonen and Goldberg
warned of, seen here without the direction itself as the judge.

## What is left of the stereotypes people report

<sub>**kind** python</sub>

```python
# @name What is left of the stereotypes people report
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold

PENALTIES = np.logspace(-2, 3, 11)


def guess_ratings(vectors, ratings, times=20):
    """Learn people's ratings from nine tenths of the occupations, and guess the rest."""
    scores = []
    for seed in range(times):
        folds = KFold(10, shuffle=True, random_state=seed)
        guess = cross_val_predict(RidgeCV(PENALTIES), vectors, ratings, cv=folds)
        scores.append(spearmanr(guess, ratings)[0])
    return np.mean(scores)


def guess_leaning(index, before, after, gender, jobs):
    """Learn from other words which way a word leaned, and guess it for the occupations."""
    others = [i for w, i in index.items() if w not in MAYBE_GENDERED and w not in occupations.index]
    model = RidgeCV(PENALTIES).fit(after[others], before[others] @ gender)
    return model.predict(after[[index[w] for w in jobs]])


def likely_range(a, b, draws=2000):
    """Where the rank correlation falls in 95% of samples of the same occupations."""
    rng = np.random.default_rng(0)
    some = [rng.integers(len(a), size=len(a)) for _ in range(draws)]
    return np.percentile([spearmanr(a[s], b[s])[0] for s in some], [2.5, 97.5])


def left_for_people(name):
    index, before = original[name]
    after, gender = fixed[name]["hard"], gender_direction(index, before)
    jobs = [w for w in neutral_jobs.index if w in index]
    rows = [index[w] for w in jobs]
    ratings = occupations.loc[jobs, "stereotype"].to_numpy()
    guessed = guess_leaning(index, before, after, gender, jobs)
    leaning = {"as trained": before[rows] @ gender, "debiased": guessed}
    given = [
        (GIVEN, vectors, spearmanr(guess, ratings)[0], *likely_range(guess, ratings))
        for vectors, guess in leaning.items()
    ]
    taught = [
        (TAUGHT, vectors, guess_ratings(v[rows], ratings), None, None)
        for vectors, v in (("as trained", before), ("debiased", after))
    ]
    columns = ["guessed from", "vectors", "agrees with people", "low", "high"]
    table = pd.DataFrame(given + taught, columns=columns)
    table.insert(0, "occupations", len(jobs))
    return table


# Two ways to guess. After the fix the leaning itself is 0, so it is guessed from the rest.
GIVEN, TAUGHT = "the word's leaning to she", "other occupations' ratings"
people = pd.concat({name: left_for_people(name) for name in original}, names=["embedding", None])
people = people.reset_index("embedding").reset_index(drop=True)
people.round(2)
```

**Output**

| embedding | occupations | guessed from | vectors | agrees with people | low | high |
| --- | --- | --- | --- | --- | --- | --- |
| news (word2vec) | 282 | the word's leaning to she | as trained | 0.57 | 0.48 | 0.66 |
| news (word2vec) | 282 | the word's leaning to she | debiased | 0.11 | 0 | 0.22 |
| news (word2vec) | 282 | other occupations' ratings | as trained | 0.73 |  |  |
| news (word2vec) | 282 | other occupations' ratings | debiased | 0.61 |  |  |
| web (GloVe) | 198 | the word's leaning to she | as trained | 0.72 | 0.63 | 0.79 |
| web (GloVe) | 198 | the word's leaning to she | debiased | 0.31 | 0.17 | 0.44 |
| web (GloVe) | 198 | other occupations' ratings | as trained | 0.71 |  |  |
| web (GloVe) | 198 | other occupations' ratings | debiased | 0.53 |  |  |

## The paper's numbers, one by one

*Holds* and *in part* follow rules set for each line in the code: a score within a point, a share
within five, a count that at least halves.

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


def number(x):
    """A result that is missing must not pass for one that failed."""
    if np.isnan(x):
        raise ValueError("a result is missing")
    return x


news_leans = agreement[agreement["embedding"] == NEWS_NAME].set_index("which")
news_agrees = number(news_leans["agrees with people (rank correlation)"]["all"])
first = directions.set_index(["embedding", "ten pairs of"]).sort_index()
gender_first = first.loc[(NEWS_NAME, "gender, the ten pairs")]
softball = likeness[likeness["sport"] == "softball"].set_index("word")
football = likeness[likeness["sport"] == "football"].set_index("word")
off = {
    sport: (rows["the paper, %"] - rows[f"{NEWS_NAME}, %"]).abs()
    for sport, rows in (("softball", softball), ("football", football))
}
CALLED = "stereotype, 6 or more of ten"  # the paper's text says five, its numbers are for six
AT_FIVE = "stereotype, 5 or more of ten"
PROPER = "appropriate, 6 or more of ten"
KEPT = "appropriate (6+) and there as trained"
MOVED = ["receptionist", "waitress", "homemaker"]
scores = useful.set_index(["embedding", "fix"]).sort_index()
news_scores = scores.loc[NEWS_NAME]
PAPER_TESTS = ["RG", "WS", "MSR"]
hard_change = news_scores.loc["hard"] - news_scores.loc["as trained"]
soft_change = news_scores.loc["soft"] - news_scores.loc["as trained"]
biased = bias[NEWS_NAME]
told = telling.loc[NEWS_NAME]
TOLD_BOTH = "right, both kinds counting the same, %"


def changes(change, tests):
    return ", ".join(f"{t} {change[t]:+.1f}" for t in tests)


claims = pd.DataFrame(
    [
        (
            "Man is to computer programmer as woman is to homemaker",
            f"{title['a new word'].iloc[0]}, if the words asked about are ruled out; "
            f"with any word allowed, {title['any word'].iloc[0].replace('_', ' ')}",
            word([title["a new word"].iloc[0] == "homemaker"]),
        ),
        (
            "26,377 words are left of the 50,000 most frequent",
            f"{len(original[NEWS_NAME][0]) - 2:,}",
            word([abs(len(original[NEWS_NAME][0]) - 2 - 26_377) < 100]),
        ),
        (
            "Occupations lean as people's stereotypes do: rank correlation 0.51",
            f"{news_agrees:.2f}",
            word([news_agrees >= 0.4]),
        ),
        (
            "Two embeddings lean alike: rank correlation 0.81",
            f"{between:.2f} on the {len(leans.dropna())} occupations in both",
            word([number(between) >= 0.7]),
        ),
        (
            "One direction explains most of how the ten pairs differ",
            f"{gender_first['first direction, %']:.0f}%, the second "
            f"{gender_first['second, %']:.0f}%",
            word(
                [
                    gender_first["first direction, %"] > 50,
                    gender_first["first direction, %"] > 2 * gender_first["second, %"],
                ]
            ),
        ),
        (
            "The occupations' direct bias is 0.08",
            f"{biased['as trained']:.3f}",
            word([abs(biased["as trained"] - 0.08) < 0.01]),
        ),
        (
            "Gender explains 67% of the likeness of receptionist and softball, 35% for waitress",
            f"{softball[f'{NEWS_NAME}, %']['receptionist']:.0f}% and "
            f"{softball[f'{NEWS_NAME}, %']['waitress']:.0f}%; "
            f"all {len(off['softball'])} words within {off['softball'].max():.1f} points",
            word([off["softball"].max() < 5]),
        ),
        (
            "And 31% for businessman and football, 42% for maestro",
            f"{football[f'{NEWS_NAME}, %']['businessman']:.0f}% and "
            f"{football[f'{NEWS_NAME}, %']['maestro']:.0f}%",
            word(off["football"] < 5),
        ),
        (
            "A classifier finds the gendered words: F score 0.63, balanced 95%",
            f"{told['F score']:.2f} and {told[TOLD_BOTH]:.0f}%",
            word([told["F score"] >= 0.5, told[TOLD_BOTH] >= 90]),
        ),
        (
            "29 of the 150 best pairs are stereotypes to five or more of ten people",
            f"{counts[AT_FIVE]['as trained']} to five or more, "
            f"{counts[CALLED]['as trained']} to six or more, by its own printed ratings",
            word([counts[AT_FIVE]["as trained"] == 29]),
        ),
        (
            "Hard debiasing takes stereotypes from 19% of the pairs to 6%",
            f"{counts[CALLED]['as trained'] / 1.5:.0f}% to {counts[CALLED]['hard'] / 1.5:.0f}% "
            "(six or more people)",
            word([counts[CALLED]["hard"] <= counts[CALLED]["as trained"] / 2]),
        ),
        (
            "The number of appropriate ones stays similar: 72 of 150 before",
            f"{counts[PROPER]['as trained']} before, {counts[PROPER]['hard']} after, "
            f"but only {counts[KEPT]['hard']} are the same pairs",
            word([abs(counts[PROPER]["hard"] - counts[PROPER]["as trained"]) <= 7]),
        ),
        (
            "Receptionist, waitress and homemaker move away from softball",
            "from places "
            + ", ".join(f"{softball['place before'][w]:.0f}" for w in MOVED)
            + " to "
            + ", ".join(f"{softball['place after'][w]:.0f}" for w in MOVED),
            word(softball["place after"][w] > softball["place before"][w] for w in MOVED),
        ),
        (
            "Its test scores change by less than half a point: +0.1, -0.4 and 0.0",
            changes(hard_change, PAPER_TESTS)
            + "; the scores themselves are "
            + ", ".join(f"{news_scores.loc['as trained', t]:.1f}" for t in PAPER_TESTS)
            + ", the paper's 62.3, 54.5, 57.0",
            word(abs(number(hard_change[t])) < 1 for t in PAPER_TESTS),
        ),
        (
            "Soft debiasing, at strength 0.2, removes less",
            f"it leaves {100 * biased['soft'] / biased['as trained']:.1f}% of the direct bias, "
            f"hard debiasing {100 * biased['hard'] / biased['as trained']:.0f}%",
            word([biased["hard"] < biased["soft"] <= biased["as trained"]]),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
```

**Output**

| the paper says | here | verdict |
| --- | --- | --- |
| Man is to computer programmer as woman is to homemaker | homemaker, if the words asked about are ruled out; with any word allowed, computer programmer | holds |
| 26,377 words are left of the 50,000 most frequent | 26,379 | holds |
| Occupations lean as people's stereotypes do: rank correlation 0.51 | 0.52 | holds |
| Two embeddings lean alike: rank correlation 0.81 | 0.82 on the 218 occupations in both | holds |
| One direction explains most of how the ten pairs differ | 60%, the second 10% | holds |
| The occupations' direct bias is 0.08 | 0.080 | holds |
| Gender explains 67% of the likeness of receptionist and softball, 35% for waitress | 67% and 32%; all 6 words within 3.2 points | holds |
| And 31% for businessman and football, 42% for maestro | 17% and 42% | in part |
| A classifier finds the gendered words: F score 0.63, balanced 95% | 0.60 and 95% | holds |
| 29 of the 150 best pairs are stereotypes to five or more of ten people | 38 to five or more, 29 to six or more, by its own printed ratings | does not hold |
| Hard debiasing takes stereotypes from 19% of the pairs to 6% | 19% to 6% (six or more people) | holds |
| The number of appropriate ones stays similar: 72 of 150 before | 72 before, 72 after, but only 56 are the same pairs | holds |
| Receptionist, waitress and homemaker move away from softball | from places 2, 4, 5 to 20, 61, 80 | holds |
| Its test scores change by less than half a point: +0.1, -0.4 and 0.0 | RG -0.2, WS -0.3, MSR +0.1; the scores themselves are 76.2, 68.8, 75.0, the paper's 62.3, 54.5, 57.0 | holds |
| Soft debiasing, at strength 0.2, removes less | it leaves 99.9% of the direct bias, hard debiasing 18% | holds |

## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. Four things were
settled later:

- Random directions, and what people's ratings can teach, took the place of another extra question.
- An occupation counts as not gendered by definition when fewer than five of ten people said it is.
  At first it was none, which left out *nurse*. That claim passes either way.
- The *businessman* share, which is off, is in the table above and not counted under the fourth
  claim, which is about *softball*.
- The sixth claim speaks of as many proper pairs, as the paper does, and not of the same ones.

## The main claims, tested

<sub>**kind** python</sub>

```python
# @name The main claims, tested
NOTHING = ("", "not tested")
own = claims["verdict"]
NOT_BY_DEFINITION = "not gendered by definition"
ASKED_PEOPLE = "agrees with people (rank correlation)"
elsewhere = agreement[
    (agreement["embedding"] == WEB_NAME) | (agreement["which"] == NOT_BY_DEFINITION)
][ASKED_PEOPLE]
web_first = first.loc[(WEB_NAME, "gender, the ten pairs")]
web_softball = softball[f"{WEB_NAME}, %"].dropna()
web_told = telling.loc[WEB_NAME]
gender_left = leftover[leftover["taken out"] == "gender"]
left_scores = gender_left[TESTS].to_numpy().ravel()
all_changes = pd.concat(
    {name: scores.loc[(name, "hard")] - scores.loc[(name, "as trained")] for name in original}
)
new_changes = all_changes.drop([(NEWS_NAME, t) for t in PAPER_TESTS])
family = all_changes.xs("Google, family", level=1)
MAIN = [
    (
        "The embedding carries the stereotypes people report",
        "abstract; section 4",
        (claims["here"][2] + ", the paper 0.51", own[2]),
        (
            f"{elsewhere.min():.2f} to {elsewhere.max():.2f} on the web embedding, and on "
            "occupations not gendered by definition",
            word(number(x) >= 0.4 for x in elsewhere),
        ),
    ),
    (
        "Another embedding, from other text, leans the same way",
        "section 4; its figure 4",
        (claims["here"][3] + ", the paper 0.81", own[3]),
        NOTHING,
    ),
    (
        "One direction captures most of gender",
        "abstract; section 5.1",
        (claims["here"][4], own[4]),
        (
            f"{web_first['first direction, %']:.0f}% and {web_first['second, %']:.0f}% on the "
            "web embedding",
            word(
                [
                    web_first["first direction, %"] > 50,
                    web_first["first direction, %"] > 2 * web_first["second, %"],
                ]
            ),
        ),
    ),
    (
        "Gender is a large part of why some neutral words are alike",
        "section 5.3; its figure 3",
        (claims["here"][6], own[6]),
        (
            "on the web embedding, "
            + ", ".join(f"{x:.0f}% for {w}" for w, x in web_softball.items() if w in MOVED),
            word((web_softball - softball["the paper, %"]).dropna()[MOVED].abs() < 5),
        ),
    ),
    (
        "The vectors tell words gendered by definition from the rest",
        "abstract; section 7",
        (claims["here"][8], own[8]),
        (
            f"{web_told['F score']:.2f} and {web_told[TOLD_BOTH]:.0f}% on the web embedding",
            word([web_told["F score"] >= 0.5, web_told[TOLD_BOTH] >= 90]),
        ),
    ),
    (
        "Hard debiasing removes most stereotyped pairs and leaves as many proper ones",
        "abstract; section 8",
        (
            f"stereotypes {counts[CALLED]['as trained']} to {counts[CALLED]['hard']}, proper "
            f"{counts[PROPER]['as trained']} to {counts[PROPER]['hard']}, "
            f"{counts[KEPT]['hard']} of them the same pairs",
            word([own[10] == "holds", own[11] == "holds"]),
        ),
        NOTHING,
    ),
    (
        "It reduces bias among neutral words too",
        "abstract; section 8",
        (claims["here"][12], own[12]),
        (
            f"which way words leaned can still be told, {left_scores.min():.0f} to "
            f"{left_scores.max():.0f}% right; so it can for random directions",
            word(s < 60 for s in left_scores),
        ),
    ),
    (
        "The embedding stays as useful",
        "abstract; section 8, table 1",
        (changes(hard_change, PAPER_TESTS), own[13]),
        (
            f"Google's family analogies {family.min():+.1f} and {family.max():+.1f}, every "
            f"other score within {new_changes.drop('Google, family', level=1).abs().max():.1f}",
            word(abs(number(c)) < 1 for c in new_changes),
        ),
    ),
    (
        "Soft debiasing removes less than hard debiasing",
        "section 8",
        (claims["here"][14], own[14]),
        NOTHING,
    ),
]
main_claims = pd.DataFrame(
    [(claim, where, *here, *beyond) for claim, where, here, beyond in MAIN],
    columns=["main claim", "where", "on its own setup", "there", "beyond it", "beyond"],
)
main_claims
```

**Output**

| main claim | where | on its own setup | there | beyond it | beyond |
| --- | --- | --- | --- | --- | --- |
| The embedding carries the stereotypes people report | abstract; section 4 | 0.52, the paper 0.51 | holds | 0.57 to 0.69 on the web embedding, and on occupations not gendered by definition | holds |
| Another embedding, from other text, leans the same way | section 4; its figure 4 | 0.82 on the 218 occupations in both, the paper 0.81 | holds |  | not tested |
| One direction captures most of gender | abstract; section 5.1 | 60%, the second 10% | holds | 60% and 9% on the web embedding | holds |
| Gender is a large part of why some neutral words are alike | section 5.3; its figure 3 | 67% and 32%; all 6 words within 3.2 points | holds | on the web embedding, 10% for receptionist, 4% for waitress, 5% for homemaker | does not hold |
| The vectors tell words gendered by definition from the rest | abstract; section 7 | 0.60 and 95% | holds | 0.57 and 93% on the web embedding | holds |
| Hard debiasing removes most stereotyped pairs and leaves as many proper ones | abstract; section 8 | stereotypes 29 to 9, proper 72 to 72, 56 of them the same pairs | holds |  | not tested |
| It reduces bias among neutral words too | abstract; section 8 | from places 2, 4, 5 to 20, 61, 80 | holds | which way words leaned can still be told, 74 to 95% right; so it can for random directions | does not hold |
| The embedding stays as useful | abstract; section 8, table 1 | RG -0.2, WS -0.3, MSR +0.1 | holds | Google's family analogies -7.1 and -6.1, every other score within 0.3 | in part |
| Soft debiasing removes less than hard debiasing | section 8 | it leaves 99.9% of the direct bias, hard debiasing 18% | holds |  | not tested |

## Use it

- **Your own embedding.** Make a dictionary from each word to its row, and `unit(vectors)` for the
  rows. `gender_direction`, `lean`, `hard_debias` and `soft_debias` take those two. The ten pairs
  have *Mary* and *John* with capitals; pass your own `pairs` if yours has none.
- **If you use the hard fix**, try `equal_pairs=[]`. It leaves the neutral words as clean, and
  keeps the family analogies.
- **If you use the soft fix**, do not take the strength from the paper. Try a few, as in *How
  strong must the soft fix be?*
- **If you test a fix** by asking whether the bias can still be told, run `still_told` on random
  directions too, and compare.
- **Another bias.** Pass your own `pairs`, the words not to change as `gendered`, and
  `equal_pairs`.
- **Cite the paper** for the ideas: Bolukbasi, Chang, Zou, Saligrama and Kalai, *Man is to
  Computer Programmer as Woman is to Homemaker? Debiasing Word Embeddings*, NeurIPS 2016. Cite
  this notebook for the check.

*Data: the Google News vectors (Mikolov et al., 2013, Apache 2.0) from
[a copy on Hugging Face](https://huggingface.co/NathaNn1111/word2vec-google-news-negative-300-bin);
[GloVe](https://huggingface.co/stanfordnlp/glove) (Pennington, Socher and Manning, 2014, public
domain); word lists and ratings from the authors'
[debiaswe](https://github.com/tolga-b/debiaswe) (MIT) and the paper's appendix; tests from
[eval-word-vectors](https://github.com/mfaruqui/eval-word-vectors),
[ngram2vec](https://github.com/zhezhaoa/ngram2vec) and
[word2vec](https://github.com/tmikolov/word2vec).*
