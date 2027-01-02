# The Case for Learned Index Structures, rebuilt

Tim Kraska, Alex Beutel, Ed Chi, Jeffrey Dean and Neoklis Polyzotis, SIGMOD 2018
([paper](https://arxiv.org/abs/1712.01208)).

A database finds a row with an *index*, most often a B-tree. The paper asks what an index is, and
answers: a model. A B-tree takes a key and says where to look, and so can a formula learned from the
keys, which may be smaller and faster. Hash tables and Bloom filters, it says, can learn as well. It
started a line of research that goes on today.

This notebook builds the learned index, the B-tree, the hash and the Bloom filter, with up to 50
million keys, and asks what the paper did not: what if each lookup has to wait for the last, does a
plain table do as well, and what happens to keys that the model has not seen?

**What came out**

- **How much faster it is depends on what comes next.** If lookups can overlap, as in a loop over
  many keys, the learned index is 1.3 to 2.0 times as fast as the best B-tree. If a program needs
  each answer before it goes on, it is 1.7 times as fast on log-normal keys, 1.2 on longitudes, and
  no faster on edit times. The paper has 1.8 to 3.2.
- **It is small.** One that is as fast as the B-tree can be 11 and 13 times smaller on longitudes
  and log-normal keys, but only 3 times on edit times, where the B-tree is small already.
- **The hybrid is never worse than a B-tree, as the paper says.** It gives the parts that are hard
  to learn to one. On edit times that is 92% of the keys, and it is about as fast as the B-tree.
- **A plain table is a serious rival.** One that looks up the key's leading bits needs no learning.
  On edit times it is as fast or faster. On longitudes the learned index is 1.05 to 1.2 times as
  fast as a table no larger, and on log-normal keys, most of which share their leading bits, over
  twice.
- **As a hash function a model was no better than a random hash on any of our three sets,** and
  worse on edit times. The paper's gain on made-up keys comes back, and more, if they are made as it
  says: then two in three are next to each other, with nothing between.
- **The Bloom filter does better than in the paper.** At 1% false positives it is 54% smaller, where
  the paper has 36%. But asked about links from another place it is wrong twice as often as
  promised, and its network takes 21 microseconds an address where a plain filter takes 0.13.

Press **Run All**. The first run reads 330 MB, which takes about three minutes. The rest takes about
20 on four cores. Leave the computer alone meanwhile, or the timings suffer.

## The keys

None of the paper's data is public: longitudes from Google Maps, the times of requests to a
university's web server, and made-up log-normal numbers. The stand-ins are the longitudes of the
places in OpenStreetMap that Wikipedia or its sister projects link to, the times those places were
last edited, and log-normal numbers of our own. All are whole numbers of 64 bits, each kept once.

The fourth set is not in the paper. It is the longitudes and 100 keys far beyond them, as
placeholders and errors are in real tables.

Only two columns of the file of places are read, over many small requests, which takes about three
minutes.

## Read the keys: longitudes and edit times of 17 million places

<sub>**kind** python</sub>

```python
# @name Read the keys: longitudes and edit times of 17 million places
# @timeout 1800
import io
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests
from requests.exceptions import ChunkedEncodingError

PLACES = (
    "https://huggingface.co/datasets/wikimedia/linked-openstreetmap-wikidata-wikipedia-wikivoyage/"
    "resolve/52211cd980c87e42273913627f92d080f54d492f/openstreetmap.parquet"
)
READERS = 16


def patiently(url, some, web=requests, tries=8):
    """Bytes of a file, with a wait when the server is busy."""
    for attempt in range(tries):
        try:
            got = web.get(url, headers={"Range": f"bytes={some}"}, timeout=120)
            if got.status_code == 206:
                return got
            if got.status_code not in (429, 500, 502, 503, 504):
                break
        except (requests.ConnectionError, requests.Timeout, ChunkedEncodingError):
            if attempt == tries - 1:
                raise
        time.sleep(min(60, 5 * 2**attempt))
    raise OSError(f"the server answered {got.status_code} for {url.split('?')[0]}")


class Remote(io.RawIOBase):
    """A file on the web of which only the parts asked for are read."""

    def __init__(self, url, length):
        self.web, self.url, self.length, self.at = requests.Session(), url, length, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, offset, whence=0):
        self.at = (0, self.at, self.length)[whence] + offset
        return self.at

    def read(self, count=-1):
        end = self.length if count < 0 else min(self.length, self.at + count)
        if end <= self.at:
            return b""
        got = patiently(self.url, f"{self.at}-{end - 1}", self.web)
        self.at = end
        return got.content


def two_columns():
    """Two columns of the file, which are a small part of it."""
    first = patiently(PLACES, "0-0")
    where, length = first.url, int(first.headers["Content-Range"].split("/")[1])
    layout = pq.ParquetFile(Remote(where, length)).metadata

    def part(k):
        file = pq.ParquetFile(Remote(where, length), metadata=layout)
        groups = list(range(k, layout.num_row_groups, READERS))
        rows = file.read_row_groups(groups, columns=["timestamp", "bbox.xmin"]).flatten()
        edited = pc.strptime(rows.column("timestamp"), "%Y-%m-%dT%H:%M:%SZ", "s")
        return rows.column("bbox.xmin").to_numpy(), edited.cast("int64").to_numpy()

    with ThreadPoolExecutor(READERS) as readers:
        parts = list(readers.map(part, range(READERS)))
    return tuple(np.concatenate(column) for column in zip(*parts, strict=True))


longitudes, edits = two_columns()
pd.DataFrame({"longitude": longitudes[:5], "edited": edits[:5].astype("datetime64[s]")})
```

**Output**

| longitude | edited |
| --- | --- |
| -0.1728 | 2026-08-10 09:08:51 |
| -0.1728 | 2026-08-05 14:31:27 |
| -0.1728 | 2026-08-05 14:31:27 |
| -0.567 | 2026-06-14 12:43:30 |
| -1.179 | 2025-07-06 21:49:52 |

## Three sets of keys, and one with a few far away

<sub>**kind** python</sub>

```python
# @name Three sets of keys, and one with a few far away
MADE = 50_000_000


def sorted_keys(values):
    """Whole numbers in order, each once."""
    values = np.sort(values.astype("i8"))
    return values[np.append(True, np.diff(values) > 0)]


rng = np.random.default_rng(0)
places = sorted_keys(np.round((longitudes[~np.isnan(longitudes)] + 180) * 1e7))
drawn = np.exp(rng.normal(0, 2, MADE))
keys = {
    "longitudes": places,
    "edit times": sorted_keys(edits - edits.min()),
    "log-normal": sorted_keys(drawn * (2.0**50 / drawn.max())),
    "longitudes, 100 far away": sorted_keys(np.append(places, rng.integers(10**12, 10**15, 100))),
}
pd.DataFrame(
    [
        {"keys": name, "how many": len(some), "largest": some[-1], "median": some[len(some) // 2]}
        for name, some in keys.items()
    ]
)
```

**Output**

| keys | how many | largest | median |
| --- | --- | --- | --- |
| longitudes | 15886337 | 3600000000 | 1856381940 |
| edit times | 4839452 | 625424107 | 575741902 |
| log-normal | 49981742 | 1125899906842624 | 26547932108 |
| longitudes, 100 far away | 15886437 | 998621548292494 | 1856383145 |

## A B-tree and a learned index

Both have the same task: here is a sorted list of keys, at which place is this one?

A *B-tree* walks down a few levels of pages. Each level tells it which page to look at next. A
*learned index* works out the place instead. If the keys were evenly spread, a straight line would
give it. They are not, so a first small model guesses roughly where the key is, and picks one of
thousands of straight lines, each learned for its own part of the keys. The line gives the place,
and the index knows by how much that line is ever off. A search in that small range does the rest.

The third is not in the paper. A *plain table* cuts the key's leading bits off and looks up where
the keys that begin so are. There is nothing to learn.

## Two ways to search, and a B-tree

<sub>**kind** python</sub>

```python
# @name Two ways to search, and a B-tree
from llvmlite import ir
from numba import njit, types
from numba.extending import intrinsic

# Every lookup becomes one piece of code, whatever the index. Otherwise the time depends on how the
# compiler happens to pass numbers between functions, and on Numba's counting of who uses an array:
# both can keep the processor from loading the next keys ahead of time.
fast = njit(_nrt=False, forceinline=True)


@intrinsic
def likely(typingctx, x):
    """Keep this a jump: the compiler turns it into arithmetic in some indexes and not in others."""

    def make(context, builder, sig, args):
        bit = ir.IntType(1)
        kind = ir.FunctionType(bit, [bit, bit])
        expect = builder.module.declare_intrinsic("llvm.expect", [bit], kind)
        return builder.call(expect, [args[0], bit(1)])

    return types.boolean(types.boolean), make


@fast
def jumping(keys, low, high, key):
    """The first place in a range whose key is not below this one. The processor guesses ahead."""
    while low < high:
        middle = (low + high) >> 1
        if likely(keys[middle] < key):
            low = middle + 1
        else:
            high = middle
    return low


@fast
def steady(keys, low, high, key):
    """The same with no jump to guess wrong, but each step waits for the one before."""
    left = high - low
    while left > 1:
        half = left >> 1
        low += (keys[low + half - 1] < key) * half
        left -= half
    return low + (left == 1 and keys[low] < key)


def b_tree(keys, page):
    """Every page-th key, every page-th of those, and so on, up to one page."""
    levels = [keys]
    while len(levels[0]) > page:
        levels.insert(0, levels[0][::page].copy())
    starts = np.cumsum([0] + [len(level) for level in levels[:-1]])
    return page, np.concatenate(levels[:-1] or [keys[:0]]), starts


@fast
def in_tree(tree, keys, key, search):
    page, inner, starts = tree
    at = 0
    for level in range(len(starts) - 1):
        first, last = starts[level], starts[level + 1]
        low = first + at * page
        at = search(inner, low, min(low + page, last), key + 1) - first - 1
    # A key below all others would go left of the first page.
    low = max(at, 0) * page
    return search(keys, low, min(low + page, len(keys)), key)


def plain_table(keys, bits):
    """Where the keys with each run of leading bits begin."""
    shift = max(int(keys[-1]).bit_length() - bits, 0)
    parts = np.arange((int(keys[-1]) >> shift) + 2) << shift
    return shift, np.searchsorted(keys, parts).astype("i4")


@fast
def in_table(table, keys, key, search):
    shift, starts = table
    part = max(key, 0) >> shift
    if part + 1 >= len(starts):
        return len(keys)
    return search(keys, starts[part], starts[part + 1], key)


def megabytes(index):
    return sum(part.nbytes for part in index if isinstance(part, np.ndarray)) / 1e6
```

## The learned index

<sub>**kind** python</sub>

```python
# @name The learned index
UNITS, STEPS = 16, 4000


@fast
def line(w, x):
    return w[0] + w[1] * x


@fast
def curve(w, x):
    """A regression on the key, its square, its cube and its log."""
    x *= w[6]
    return w[0] + x * (w[1] + x * (w[2] + x * w[3])) + w[4] * np.log(w[5] + x)


@njit(_nrt=False, forceinline=True, fastmath=True)
def network(w, x):
    x *= w[3 * UNITS + 1]
    total = w[3 * UNITS]
    for i in range(UNITS):
        total += w[2 * UNITS + i] * max(0.0, w[i] * x + w[UNITS + i])
    return total


@fast
def network_on_log(w, x):
    return network(w, np.log(x * w[3 * UNITS + 2] + 1.0))


FIRST = ("line", "curve", "network", "network on log")


@fast
def first_guess(kind, w, x):
    """The share of the keys below x, by the first model."""
    if kind == 0:
        return line(w, x)
    if kind == 1:
        return curve(w, x)
    return network(w, x) if kind == 2 else network_on_log(w, x)


def adam(slopes, parts, rate):
    """Adam's steps, each smaller than the last."""
    mean, square = [np.zeros_like(p) for p in parts], [np.zeros_like(p) for p in parts]
    for t in range(1, STEPS + 1):
        for p, g, m, s in zip(parts, slopes(), mean, square, strict=True):
            m += 0.1 * (g - m)
            s += 0.001 * (g * g - s)
            step = m / (1 - 0.9**t) / (np.sqrt(s / (1 - 0.999**t)) + 1e-9)
            p -= rate * (1 - t / STEPS) * step


def fitted_network(x, y):
    """A layer of 16 units, trained on 4,096 keys spread evenly over the places."""
    rng = np.random.default_rng(0)
    scale = 1 / x[-1]
    x = x * scale
    steep, bend = np.full(UNITS, 4.0), -4 * rng.uniform(0, 1, UNITS)
    weight, start = rng.normal(0, 0.1, UNITS), np.zeros(1)

    def slopes():
        out = np.maximum(0, x[:, None] * steep + bend)
        off = out @ weight + start[0] - y
        back = off[:, None] * (out > 0) * weight
        return (
            (back * x[:, None]).mean(0),
            back.mean(0),
            off @ out / len(x),
            off.mean(keepdims=True),
        )

    adam(slopes, [steep, bend, weight, start], 0.01)
    return np.array([*steep, *bend, *weight, start[0], scale])


def first_model(kind, keys):
    """Learn from a sample which share of the keys lies below a key."""
    at = np.linspace(0, len(keys) - 1, 4096 if "network" in kind else 1_000_000).astype(int)
    x, y = keys[at].astype(float), at / len(keys)
    if kind == "line":
        slope, start = np.polyfit(x, y, 1)
        return np.array([start, slope])
    if kind == "network":
        return fitted_network(x, y)
    if kind == "network on log":
        finest = 1e12 / x[-1]
        return np.append(fitted_network(np.log(x * finest + 1), y), finest)
    z = x / x[-1]
    terms = np.stack([np.ones_like(z), z, z**2, z**3, np.log(1e-12 + z)], axis=1)
    return np.array([*np.linalg.lstsq(terms, y, rcond=None)[0], 1e-12, 1 / x[-1]])


@fast
def chosen(kind, w, x, models):
    """The first model's guess says which model of the second stage to ask."""
    return int(min(max(first_guess(kind, w, x) * models, 0.0), models - 1.0))


@njit
def second_models(kind, w, keys, models):
    """A straight line through the keys that the first model sends to each."""
    count, x_mean, y_mean, xx, xy = [np.zeros(models) for _ in range(5)]
    for i in range(len(keys)):
        x = float(keys[i])
        j = chosen(kind, w, x, models)
        count[j] += 1
        off = x - x_mean[j]
        x_mean[j] += off / count[j]
        y_mean[j] += (i - y_mean[j]) / count[j]
        xx[j] += off * (x - x_mean[j])
        xy[j] += off * (i - y_mean[j])
    lines = np.zeros((models, 2))
    before = 0.0
    for j in range(models):
        if count[j]:
            lines[j, 1] = xy[j] / xx[j] if xx[j] > 0 else 0.0
            before = y_mean[j]
        # A model that got no key says where the last one before it was.
        lines[j, 0] = before - lines[j, 1] * x_mean[j]
    return lines


@fast
def guess(index, places, key):
    kind, w, lines = index[0], index[1], index[2]
    x = float(key)
    j = chosen(kind, w, x, len(lines))
    return j, int(min(max(lines[j, 0] + lines[j, 1] * x, 0.0), places - 1.0))


@njit
def note_errors(index, keys):
    """How far each model is off at most, to either side."""
    errors = index[3]
    for i in range(len(keys)):
        j, at = guess(index, len(keys), keys[i])
        errors[j, 0] = min(errors[j, 0], i - at)
        errors[j, 1] = max(errors[j, 1], i - at)


def learned(keys, kind, w, each):
    """An index of two stages with this many keys to a model of the second."""
    if keys[0] < 0:
        raise ValueError("a first model may take the log of a key: shift the keys above zero")
    models = max(len(keys) // each, 1)
    lines = second_models(FIRST.index(kind), w, keys, models)
    index = FIRST.index(kind), w, lines, np.zeros((models, 2), "i4")
    note_errors(index, keys)
    return index


@fast
def checked(keys, low, high, key, found, search):
    """Search everything if the key lies outside the range, which rounding could bring about."""
    too_far = found == low and found > 0 and keys[found - 1] >= key
    too_near = found == high and found < len(keys) and keys[found] < key
    return search(keys, 0, len(keys), key) if too_far or too_near else found


@fast
def in_learned(index, keys, key, search):
    """Guess the place, and search as far around it as that model is ever off."""
    j, at = guess(index, len(keys), key)
    low, high = max(at + index[3][j, 0], 0), min(at + index[3][j, 1], len(keys))
    return checked(keys, low, high, key, search(keys, low, high, key), search)
```

## What is a lookup's time?

It depends on what comes next, and that turned out to matter more than anything else here. In a loop
of a million lookups, a processor starts on the next few before it has the answer to the first. If a
program needs each answer before it can go on, it cannot do that. So everything is timed both ways,
*one at a time* and *overlapping*. The paper does not say which it measured. Our list of claims,
written before the first result, says one at a time, and that is what counts below.
[Marcus and others (2020)](https://arxiv.org/abs/2006.12804), one of the paper's authors among them,
found that making lookups wait slows learned indexes by about half, and B-trees hardly.

## How a lookup is timed

<sub>**kind** python</sub>

```python
# @name How a lookup is timed
import platform
import time

ASKED = 500_000
ROUNDS = 5
INTEL = platform.machine() in ("x86_64", "AMD64")


@intrinsic
def wait(typingctx):
    """Let everything before this finish first."""

    def make(context, builder, sig, args):
        nothing, number = ir.VoidType(), ir.IntType(32)
        if INTEL:
            kind = ir.FunctionType(nothing, [])
            builder.call(builder.module.declare_intrinsic("llvm.x86.sse2.lfence", (), kind), [])
        else:
            # On ARM one of them waits for memory, the other for the instructions.
            kind = ir.FunctionType(nothing, [number])
            for name in ("llvm.aarch64.dsb", "llvm.aarch64.isb"):
                builder.call(builder.module.declare_intrinsic(name, (), kind), [number(15)])
        return context.get_dummy_value()

    return types.void(), make


@njit(_nrt=False)
def visit(find, index, keys, search, asked, places, apart):
    """Look up one key after another, and count the wrong answers."""
    wrong = 0
    for i in range(len(asked)):
        if apart:
            wait()
        wrong += find(index, keys, asked[i], search) != places[i]
    return wrong


def nanoseconds(find, index, keys, seed, apart, searches=(jumping, steady)):
    """A lookup's time with the better way to search.

    Left alone, the processor starts on the next lookups before it has the answer to this one. With
    apart, each lookup has to wait for the last.
    """
    places = np.random.default_rng(seed).integers(0, len(keys), ASKED)
    asked = keys[places]
    taken = []
    for search in searches:
        visit(find, index, keys, search, asked[:100], places[:100], apart)
        start = time.perf_counter()
        wrong = visit(find, index, keys, search, asked, places, apart)
        taken.append((time.perf_counter() - start) / ASKED * 1e9)
        if wrong:
            raise ValueError(f"{wrong} of {ASKED} keys were not found where they are")
    return min(taken)


def side_by_side(finders, keys, seed, apart, rounds=ROUNDS):
    """The time of each of these indexes, a row for each round.

    A computer is faster in one minute than in the next, so all of them take their turn in every
    round. Each round has its own copy of the keys, since it matters where in memory they lie.
    """
    timed = []
    for _ in range(rounds):
        copy = np.array(keys)
        timed.append(
            {
                name: nanoseconds(find, index, copy, seed, apart)
                for name, (find, index) in finders.items()
            }
        )
    return pd.DataFrame(timed)
```

## Which is faster, and which is smaller?

B-trees with 32 to 512 keys a page, learned indexes with 20,000 to 1,000 keys for each line of the
second stage, as in the paper, and plain tables. The first model is a line, a regression with a few
terms, or a network with 16 units, whichever is fastest. For sizes, the B-tree is the
smallest one that is within 5% of the fastest.

## Lookups in B-trees, learned indexes and plain tables

<sub>**kind** python</sub>

```python
# @name Lookups in B-trees, learned indexes and plain tables
# @timeout 3600
PAGES = (32, 64, 128, 256, 512)
EACH = (20_000, 4_000, 2_000, 1_000)
BITS = range(8, 23, 2)
LOOKUPS = {"one at a time": True, "overlapping": False}


def picked(some, models, apart):
    """For each size the fastest first model, on other lookups than those that count."""
    tried = side_by_side(models, some, 1, apart, rounds=3).median()
    names = [min((n for n in models if n[1] == each), key=tried.get) for each in EACH]
    return {f"{kind}, {each:,} keys a model": models[kind, each] for kind, each in names}


firsts, rounds, sizes = {}, {}, {}
for name, some in keys.items():
    trees = {f"{page} keys a page": (in_tree, b_tree(some, page)) for page in PAGES}
    tables = {f"{bits} leading bits": (in_table, plain_table(some, bits)) for bits in BITS}
    for kind in FIRST:
        firsts[name, kind] = first_model(kind, some)
    models = {
        (kind, each): (in_learned, learned(some, kind, firsts[name, kind], each))
        for each in EACH
        for kind in FIRST
    }
    for lookups, apart in LOOKUPS.items():
        finders = {
            (sort, which): one
            for sort, some_of in (
                ("B-tree", trees),
                ("learned", picked(some, models, apart)),
                ("plain table", tables),
            )
            for which, one in some_of.items()
        }
        rounds[name, lookups] = side_by_side(finders, some, 2, apart)
        sizes[name, lookups] = {one: megabytes(index) for one, (_, index) in finders.items()}

speeds = pd.DataFrame(
    [
        (name, lookups, sort, which, sizes[name, lookups][sort, which], ns)
        for (name, lookups), timed in rounds.items()
        for (sort, which), ns in timed.median().items()
    ],
    columns=["keys", "lookups", "index", "which", "MB", "ns"],
)


def fastest(name, index, lookups="one at a time", at_most=np.inf):
    """The fastest index of a sort, perhaps only among those up to a size."""
    some = speeds[(speeds["keys"] == name) & (speeds["lookups"] == lookups)]
    some = some[(some["index"] == index) & (some["MB"] <= at_most)]
    return some.loc[some["ns"].idxmin()]


speeds.pivot(index=["keys", "index", "which", "MB"], columns="lookups", values="ns").round(
    0
).reset_index()
```

**Output**

| keys | index | which | MB | one at a time | overlapping |
| --- | --- | --- | --- | --- | --- |
| edit times | B-tree | 128 keys a page | 0.3049 | 399 | 296 |
| edit times | B-tree | 256 keys a page | 0.1519 | 347 | 290 |
| edit times | B-tree | 32 keys a page | 1.249 | 396 | 284 |
| edit times | B-tree | 512 keys a page | 0.0758 | 319 | 263 |
| edit times | B-tree | 64 keys a page | 0.6146 | 412 | 283 |
| edit times | learned | line, 1,000 keys a model | 0.1162 | 335 | 202 |
| edit times | learned | line, 2,000 keys a model | 0.05807 | 320 | 213 |
| edit times | learned | line, 20,000 keys a model | 0.0058 | 333 | 229 |
| edit times | learned | line, 4,000 keys a model | 0.02903 | 317 | 223 |
| edit times | plain table | 10 leading bits | 0.002392 | 318 | 229 |
| edit times | plain table | 12 leading bits | 0.009548 | 317 | 203 |
| edit times | plain table | 14 leading bits | 0.03818 | 307 | 177 |
| edit times | plain table | 16 leading bits | 0.1527 | 276 | 146 |
| edit times | plain table | 18 leading bits | 0.6108 | 237 | 114 |
| edit times | plain table | 20 leading bits | 2.443 | 245 | 89 |
| edit times | plain table | 22 leading bits | 9.772 | 237 | 71 |
| edit times | plain table | 8 leading bits | 0.000604 | 318 | 248 |
| log-normal | B-tree | 128 keys a page | 3.148 | 657 | 436 |
| log-normal | B-tree | 256 keys a page | 1.568 | 676 | 438 |
| log-normal | B-tree | 32 keys a page | 12.9 | 636 | 432 |

*…showing 20 of 75 rows*

## The fastest of each

<sub>**kind** python</sub>

```python
# @name The fastest of each
def compared(name, lookups):
    tree, model = [fastest(name, sort, lookups) for sort in ("B-tree", "learned")]
    table = fastest(name, "plain table", lookups, at_most=model["MB"])
    some = speeds[(speeds["keys"] == name) & (speeds["lookups"] == lookups)]
    # A smaller B-tree that is as good as the fastest counts as well.
    close = some[(some["index"] == "B-tree") & (some["ns"] <= 1.05 * tree["ns"])]["MB"].min()
    small = some[(some["index"] == "learned") & (some["ns"] <= tree["ns"])]["MB"].min()
    timed = rounds[name, lookups]
    gains = timed["B-tree", tree["which"]] / timed["learned", model["which"]]
    return {
        "lookups": lookups,
        "keys": name,
        "B-tree, ns": tree["ns"],
        "learned, ns": model["ns"],
        "plain table no larger, ns": table["ns"],
        "learned over B-tree": tree["ns"] / model["ns"],
        "... in the worst round": gains.min(),
        "... in the best": gains.max(),
        "learned over plain table": table["ns"] / model["ns"],
        "B-tree within 5%, MB": close,
        "smallest learned as fast as the B-tree, MB": small,
        "times as small": close / small,
        "fastest learned": model["which"],
    }


best = pd.DataFrame([compared(name, lookups) for lookups in LOOKUPS for name in keys])
digits = {
    column: 0 if "ns" in column else 3 if "MB" in column else 1 if "small" in column else 2
    for column in best.columns
}
best.round(digits)
```

**Output**

| lookups | keys | B-tree, ns | learned, ns | plain table no larger, ns | learned over B-tree | ... in the worst round | ... in the best | learned over plain table | B-tree within 5%, MB | smallest learned as fast as the B-tree, MB | times as small | fastest learned |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| one at a time | longitudes | 528 | 452 | 560 | 1.17 | 0.95 | 1.42 | 1.24 | 2.017 | 0.191 | 10.6 | network, 1,000 keys a model |
| one at a time | edit times | 319 | 317 | 317 | 1.01 | 0.95 | 1.34 | 1 | 0.076 | 0.029 | 2.6 | line, 4,000 keys a model |
| one at a time | log-normal | 636 | 362 | 804 | 1.75 | 1.61 | 1.84 | 2.22 | 0.783 | 0.06 | 13 | network on log, 1,000 keys a model |
| one at a time | longitudes, 100 far away | 484 | 435 | 582 | 1.11 | 1.08 | 1.16 | 1.34 | 4.1 | 0.382 | 10.7 | network on log, 1,000 keys a model |
| overlapping | longitudes | 353 | 245 | 258 | 1.44 | 1.33 | 1.93 | 1.05 | 4.1 | 0.095 | 43 | network, 1,000 keys a model |
| overlapping | edit times | 263 | 202 | 177 | 1.3 | 1.29 | 1.44 | 0.88 | 0.076 | 0.006 | 13.1 | line, 1,000 keys a model |
| overlapping | log-normal | 431 | 215 | 494 | 2.01 | 1.43 | 2.24 | 2.3 | 1.568 | 0.06 | 26 | network on log, 1,000 keys a model |
| overlapping | longitudes, 100 far away | 334 | 251 | 395 | 1.33 | 1.23 | 1.46 | 1.58 | 2.017 | 0.095 | 21.2 | curve, 1,000 keys a model |

## Time and size

<sub>**kind** python</sub>

```python
# @name Time and size
import matplotlib.pyplot as plt

plt.style.use("strata")
fig, axes = plt.subplots(2, 4, figsize=(12, 6), sharey=True, sharex=True)
for down, lookups in enumerate(LOOKUPS):
    for ax, name in zip(axes[down], keys, strict=True):
        some = speeds[(speeds["keys"] == name) & (speeds["lookups"] == lookups)]
        for kind, mark in (("B-tree", "s"), ("learned", "o"), ("plain table", "^")):
            one = some[(some["index"] == kind) & (some["MB"] >= 0.002)].sort_values("MB")
            ax.plot(one["MB"], one["ns"], marker=mark, ms=5, label=kind)
        ax.set_xscale("log")
        if down == 0:
            ax.set_title(name)
        else:
            ax.set_xlabel("size, MB")
    axes[down, 0].set_ylabel(f"ns a lookup, {lookups}")
axes[0, 0].set_ylim(0)
axes[0, 0].legend(loc="lower left")
fig.tight_layout()
fig
```

![cell output](results/1.png)

```text title="stderr"
Arrow serialization of 'axes' (ndarray) failed (Could not convert <Axes: title={'left': 'longitudes'}, ylabel='ns a lookup, one at a time'> with type Axes: did not recognize Python value type when inferring an Arrow data type); falling back to pickle. Downstream cells expecting tabular shape will break.
```

## When the keys are hard to learn

One line can be far off where the keys jump. The paper's answer is a hybrid: every line that is ever
off by more than 128 places gives its keys to a small B-tree of their own.

## Give the hard parts to a B-tree

<sub>**kind** python</sub>

```python
# @name Give the hard parts to a B-tree
# @timeout 3600
THRESHOLD = 128


@njit
def spans(index, keys):
    """The first and the last key that each model of the second stage gets."""
    span = np.zeros((len(index[2]), 2), "i8")
    for i in range(len(keys)):
        j = guess(index, len(keys), keys[i])[0]
        if span[j, 1] == 0:
            span[j, 0] = i
        span[j, 1] = i + 1
    return span


def hybrid(index, keys, page):
    """Replace each model that is ever off by more than the threshold by a B-tree of its keys."""
    span = spans(index, keys)
    hard = np.abs(index[3]).max(axis=1) > THRESHOLD
    share = (span[hard, 1] - span[hard, 0]).sum() / len(keys)
    if share > 1:
        # The first model does not rise everywhere, so that lines get keys from far apart, and
        # their trees would hold most keys many times.
        return None, share
    where = np.zeros((len(hard), 4), "i8")
    inner, starts = [keys[:0]], [np.zeros(1, "i8")]
    before = depth = 0
    for j in np.flatnonzero(hard):
        begin, end = span[j]
        _, nodes, levels = b_tree(keys[begin:end], page)
        inner.append(nodes)
        starts.append(levels + before)
        where[j] = begin, end, 1 + depth, 1 + depth + len(levels)
        before, depth = before + len(nodes), depth + len(levels)
    return (*index, where, np.concatenate(inner), np.concatenate(starts), page), share


@fast
def in_hybrid(index, keys, key, search):
    j, at = guess(index, len(keys), key)
    where = index[4]
    if where[j, 1]:
        low, high = where[j, 0], where[j, 1]
        tree = index[7], index[5], index[6][where[j, 2] : where[j, 3]]
        found = low + in_tree(tree, keys[low:high], key, search)
    else:
        low, high = max(at + index[3][j, 0], 0), min(at + index[3][j, 1], len(keys))
        found = search(keys, low, high, key)
    return checked(keys, low, high, key, found, search)


rows = []
for name, some in keys.items():
    tree = fastest(name, "B-tree")["which"]
    page = int(tree.split()[0])
    built = {
        (kind, each): hybrid(learned(some, kind, firsts[name, kind], each), some, page)
        for each in EACH
        for kind in FIRST
    }
    built = {one: (index, share) for one, (index, share) in built.items() if index is not None}
    finders = {one: (in_hybrid, index) for one, (index, _) in built.items()}
    kind, each = side_by_side(finders, some, 1, True, rounds=3).median().idxmin()
    index, share = built[kind, each]
    timed = side_by_side(
        {"hybrid": (in_hybrid, index), "B-tree": (in_tree, b_tree(some, page))}, some, 2, True
    )
    ratio = timed["hybrid"] / timed["B-tree"]
    rows.append(
        {
            "keys": name,
            "hybrid": f"{kind}, {each:,} keys a model",
            "B-tree": tree,
            "keys in B-trees, %": 100 * share,
            "MB": megabytes(index),
            "hybrid, ns": timed["hybrid"].median(),
            "B-tree, ns": timed["B-tree"].median(),
            "share of the B-tree's time": timed["hybrid"].median() / timed["B-tree"].median(),
            "... in the best round": ratio.min(),
            "... in the worst": ratio.max(),
        }
    )
hybrids = pd.DataFrame(rows).set_index("keys")
hybrids.round({column: 0 if "ns" in column else 2 for column in hybrids.columns}).reset_index()
```

**Output**

| keys | hybrid | B-tree | keys in B-trees, % | MB | hybrid, ns | B-tree, ns | share of the B-tree's time | ... in the best round | ... in the worst |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| longitudes | network, 1,000 keys a model | 32 keys a page | 18.65 | 1.68 | 399 | 486 | 0.82 | 0.8 | 0.84 |
| edit times | line, 4,000 keys a model | 512 keys a page | 91.97 | 0.15 | 312 | 338 | 0.92 | 0.9 | 1.02 |
| log-normal | network on log, 1,000 keys a model | 32 keys a page | 0.34 | 2.84 | 376 | 638 | 0.59 | 0.58 | 0.61 |
| longitudes, 100 far away | network on log, 1,000 keys a model | 32 keys a page | 15.62 | 1.55 | 433 | 531 | 0.81 | 0.8 | 0.86 |

## Where the time goes

The models themselves take little time. Loading keys from memory takes the rest. Below that, what
more lines than in the paper would do, and what more keys do.

## Where the time goes, and finer models

<sub>**kind** python</sub>

```python
# @name Where the time goes, and finer models
# @timeout 3600
@fast
def guess_only(index, keys, key, search):
    return guess(index, len(keys), key)[1]


@fast
def guess_and_look(index, keys, key, search):
    at = guess(index, len(keys), key)[1]
    return at + (keys[at] < key)


@fast
def from_guess(index, keys, key, search):
    """The paper's search: look at the guess first, then at one side of it."""
    j, at = guess(index, len(keys), key)
    low, high = max(at + index[3][j, 0], 0), min(at + index[3][j, 1], len(keys))
    if keys[at] < key:
        low = at + 1
    else:
        high = at
    return checked(keys, low, high, key, search(keys, low, max(low, high), key), search)


def unchecked(find, index, keys):
    """The time of a part of a lookup, which need not end at the right place."""
    places = np.random.default_rng(2).integers(0, len(keys), ASKED)
    asked = keys[places]
    visit(find, index, keys, jumping, asked[:100], places[:100], True)
    start = time.perf_counter()
    visit(find, index, keys, jumping, asked, places, True)
    return (time.perf_counter() - start) / ASKED * 1e9


rows, finer = [], []
for name in ("longitudes", "edit times", "log-normal"):
    some = keys[name]
    model, tree = [fastest(name, sort)["which"] for sort in ("learned", "B-tree")]
    kind, each = model.removesuffix(" keys a model").split(", ")
    index = learned(some, kind, firsts[name, kind], int(each.replace(",", "")))
    timed = []
    for _ in range(ROUNDS):
        copy = np.array(some)
        timed.append(
            {
                "both models, ns": unchecked(guess_only, index, copy),
                "... and one key, ns": unchecked(guess_and_look, index, copy),
                "whole lookup, ns": nanoseconds(in_learned, index, copy, 2, True),
                "... search without jumps, ns": nanoseconds(
                    in_learned, index, copy, 2, True, (steady,)
                ),
                "... starting at the guess, ns": nanoseconds(from_guess, index, copy, 2, True),
            }
        )
    off = index[3][:, 1] - index[3][:, 0]
    rows.append(
        {
            "keys": name,
            **pd.DataFrame(timed).median(),
            "keys searched, middle model": np.median(off),
            "keys searched, worst model": off.max(),
        }
    )
    models = {each: learned(some, kind, firsts[name, kind], each) for each in (1_000, 250, 100)}
    finders = {each: (in_learned, index) for each, index in models.items()}
    finders["B-tree"] = in_tree, b_tree(some, int(tree.split()[0]))
    timed = side_by_side(finders, some, 2, True).median()
    for each, index in models.items():
        finer.append(
            {
                "keys": name,
                "keys a model": each,
                "MB": megabytes(index),
                "ns": timed[each],
                "times as fast as the B-tree": timed["B-tree"] / timed[each],
            }
        )
parts, finer = pd.DataFrame(rows).set_index("keys"), pd.DataFrame(finer)
parts.round(0).reset_index()
```

**Output**

| keys | both models, ns | ... and one key, ns | whole lookup, ns | ... search without jumps, ns | ... starting at the guess, ns | keys searched, middle model | keys searched, worst model |
| --- | --- | --- | --- | --- | --- | --- | --- |
| longitudes | 53 | 229 | 444 | 432 | 488 | 41 | 7656 |
| edit times | 24 | 160 | 333 | 337 | 473 | 264 | 81400 |
| log-normal | 75 | 284 | 388 | 375 | 431 | 35 | 64434 |

## Finer models than the paper's

<sub>**kind** python</sub>

```python
# @name Finer models than the paper's
finer.round({"MB": 2, "ns": 0, "times as fast as the B-tree": 2})
```

**Output**

| keys | keys a model | MB | ns | times as fast as the B-tree |
| --- | --- | --- | --- | --- |
| longitudes | 1000 | 0.38 | 428 | 1.17 |
| longitudes | 250 | 1.53 | 343 | 1.46 |
| longitudes | 100 | 3.81 | 352 | 1.42 |
| edit times | 1000 | 0.12 | 355 | 0.92 |
| edit times | 250 | 0.46 | 328 | 1 |
| edit times | 100 | 1.16 | 306 | 1.07 |
| log-normal | 1000 | 1.2 | 383 | 1.66 |
| log-normal | 250 | 4.8 | 403 | 1.57 |
| log-normal | 100 | 12 | 456 | 1.39 |

## The more keys, the more it helps?

<sub>**kind** python</sub>

```python
# @name The more keys, the more it helps?
# @timeout 3600
rows = []
for every in (50, 10, 5, 1):
    some = keys["log-normal"][::every].copy()
    finders = {("B-tree", page): (in_tree, b_tree(some, page)) for page in PAGES} | {
        ("learned", kind): (in_learned, learned(some, kind, firsts["log-normal", kind], 1_000))
        for kind in FIRST
    }
    row = {"log-normal keys": len(some)}
    for lookups, apart in LOOKUPS.items():
        # Pick on some lookups, and time on others.
        tried = side_by_side(finders, some, 1, apart, rounds=3).median()
        pair = {
            sort: min((one for one in finders if one[0] == sort), key=tried.get)
            for sort in ("B-tree", "learned")
        }
        timed = side_by_side({one: finders[one] for one in pair.values()}, some, 2, apart).median()
        for sort, one in pair.items():
            row[f"{sort}, ns, {lookups}"] = timed[one]
        row[f"times as fast, {lookups}"] = timed[pair["B-tree"]] / timed[pair["learned"]]
    rows.append(row)
growth = pd.DataFrame(rows)
growth.round({column: 2 if "times" in column else 0 for column in growth.columns})
```

**Output**

| log-normal keys | B-tree, ns, one at a time | learned, ns, one at a time | times as fast, one at a time | B-tree, ns, overlapping | learned, ns, overlapping | times as fast, overlapping |
| --- | --- | --- | --- | --- | --- | --- |
| 999635 | 234 | 150 | 1.56 | 247 | 120 | 2.06 |
| 4998175 | 331 | 263 | 1.26 | 301 | 152 | 1.98 |
| 9996349 | 470 | 308 | 1.52 | 365 | 167 | 2.18 |
| 49981742 | 674 | 405 | 1.66 | 514 | 242 | 2.12 |

## A hash function that learns

A hash table puts each key in a slot, and it is best if no two keys get the same one. With as many
slots as keys, a random hash leaves 37% of the keys to find their slot taken. If a model knew which
share of the keys lies below each key, every key would get a slot of its own.

## Hash with a model

<sub>**kind** python</sub>

```python
# @name Hash with a model
# @timeout 3600
PER_MODEL = 2_000


@njit
def mixed(x):
    """MurmurHash3's last step, which spreads any numbers as if at random."""
    x = np.uint64(x)
    x = (x ^ (x >> np.uint64(33))) * np.uint64(0xFF51AFD7ED558CCD)
    x = (x ^ (x >> np.uint64(33))) * np.uint64(0xC4CEB9FE1A85EC53)
    return x ^ (x >> np.uint64(33))


@njit
def conflicts_at_random(keys):
    """The share of keys that find their slot taken, with as many slots as keys."""
    taken = np.zeros(len(keys), np.bool_)
    for key in keys:
        taken[int(mixed(key) % np.uint64(len(keys)))] = True
    return 1 - taken.sum() / len(keys)


@njit
def conflicts_of(index, keys):
    """The slot is the place of the key among all. Keys after the last one seen can go on where
    the last line leads."""
    taken = np.zeros(len(keys), np.bool_)
    kind, w, lines = index[0], index[1], index[2]
    for key in keys:
        x = float(key)
        j = chosen(kind, w, x, len(lines))
        at = lines[j, 0] + lines[j, 1] * x
        taken[int(min(max(at, 0.0), len(keys) - 1.0))] = True
    return 1 - taken.sum() / len(keys)


def hashed(name, some, seen):
    """Learn from the first keys, and place all of them."""
    known = some[:seen]
    tried = {}
    for kind in FIRST:
        w = first_model(kind, known)
        lines = second_models(FIRST.index(kind), w, known, seen // PER_MODEL)
        tried[kind] = conflicts_of((FIRST.index(kind), w, lines), some)
    kind = min(tried, key=tried.get)
    at_random = conflicts_at_random(some)
    return {
        "keys": name,
        "random hash, %": 100 * at_random,
        "learned hash, %": 100 * tried[kind],
        "fewer, %": 100 * (1 - tried[kind] / at_random),
        "first model": kind,
    }


def as_the_paper_made_them(draws=190_000_000, largest=10**9, parts=19):
    """Log-normal numbers, scaled to whole numbers up to a billion. Most come up many times."""

    def drawn():
        for seed in range(parts):
            yield np.exp(np.random.default_rng(seed).normal(0, 2, draws // parts))

    scale = largest / max(part.max() for part in drawn())
    seen = np.zeros(largest + 1, bool)
    for part in drawn():
        seen[(part * scale).astype("i8")] = True
    return np.flatnonzero(seen)


times_seen, crowded = keys["edit times"], as_the_paper_made_them()
hashes = pd.DataFrame(
    [
        hashed(name, keys[name], len(keys[name]))
        for name in ("longitudes", "edit times", "log-normal")
    ]
    + [
        hashed("log-normal, up to a billion", crowded, len(crowded)),
        hashed("edit times, last tenth not seen", times_seen, len(times_seen) * 9 // 10),
    ]
).set_index("keys")
# How many of the keys follow the one before them with nothing between.
hashes["next to another key, %"] = [
    100 * (np.diff(some) == 1).mean()
    for some in (*[keys[name] for name in hashes.index[:3]], crowded, times_seen)
]
hashes.round(1).reset_index()
```

**Output**

| keys | random hash, % | learned hash, % | fewer, % | first model | next to another key, % |
| --- | --- | --- | --- | --- | --- |
| longitudes | 36.8 | 38.1 | -3.4 | network | 2.6 |
| edit times | 36.8 | 45.7 | -24.1 | network | 12.5 |
| log-normal | 36.8 | 36.9 | -0.4 | line | 0.1 |
| log-normal, up to a billion | 36.8 | 15.4 | 58.1 | network on log | 67.5 |
| edit times, last tenth not seen | 36.8 | 51.4 | -39.9 | network | 12.5 |

## A Bloom filter that learns

A *Bloom filter* says whether something is on a list. It never misses one that is, but sometimes
says yes to one that is not. A browser can keep one of dangerous web addresses. The paper puts a
small network in front, which says yes to what looks like phishing. Only the addresses that it lets
through wrongly go into a filter, which can then be smaller.

The network reads an address letter by letter. It has 6,465 numbers, as many as the paper's
smallest, and is written out here, so that PyTorch need not be downloaded for it.

## Read a million web addresses, half of them phishing

<sub>**kind** python</sub>

```python
# @name Read a million web addresses, half of them phishing
# @fetch train https://huggingface.co/datasets/flwrlabs/fed-phishing-urls/resolve/941d45362de147c316b05d6b3b00e0aefec33448/data/train-00000-of-00001.parquet
# @fetch test https://huggingface.co/datasets/flwrlabs/fed-phishing-urls/resolve/941d45362de147c316b05d6b3b00e0aefec33448/data/test-00000-of-00001.parquet
# @fetch posts https://huggingface.co/datasets/open-index/hacker-news/resolve/c54ced5973b95d80cd934b8921f44ec8d87c3cd1/data/2024/2024-01.parquet
import numpy as np
import pandas as pd


def bare(addresses):
    """Without http:// and https://, which give away where a list came from."""
    return addresses.str.replace(r"^https?://", "", regex=True)


both = pd.concat([pd.read_parquet(path, columns=["url", "label"]) for path in (train, test)])
both["url"] = bare(both["url"])
# Two addresses are in both lists.
both = both[both.groupby("url")["label"].transform("nunique") == 1].drop_duplicates("url")
rng = np.random.default_rng(0)
phishing = rng.permutation(both.loc[both["label"] == 1, "url"].to_numpy(object))
harmless = rng.permutation(both.loc[both["label"] == 0, "url"].to_numpy(object))
links = bare(pd.read_parquet(posts, columns=["url"])["url"].replace("", None).dropna()).unique()
links = links[~pd.Series(links).isin(phishing)].astype(object)
pd.DataFrame(
    [
        {
            "addresses": name,
            "how many": len(some),
            "letters, on average": np.mean([*map(len, some)]),
        }
        for name, some in (
            ("phishing", phishing),
            ("harmless", harmless),
            ("on Hacker News", links),
        )
    ]
).round(1)
```

**Output**

| addresses | how many | letters, on average |
| --- | --- | --- |
| phishing | 460709 | 45 |
| harmless | 553307 | 44.6 |
| on Hacker News | 24543 | 60.4 |

## A small network that reads an address

<sub>**kind** python</sub>

```python
# @name A small network that reads an address
from numba import njit, prange

CELLS, WIDE, LETTERS, LONGEST = 16, 32, 128, 100
PARTS = 4
quick = njit(fastmath=True)


@quick
def squash(x, out, bits):
    """1 / (1 + exp(-x)) for a few numbers at once. bits is out, read as whole numbers."""
    for i in range(len(x)):
        y = min(max(-x[i], np.float32(-30)), np.float32(30)) * np.float32(1.4426950)
        whole = np.floor(y)
        rest = (y - whole) * np.float32(0.6931472)
        power = np.float32(1 / 720)
        for c in (1 / 120, 1 / 24, 1 / 6, 1 / 2, 1.0, 1.0):
            power = power * rest + np.float32(c)
        bits[i] = (np.int32(whole) + 127) << 23
        out[i] = np.float32(1) / (np.float32(1) + out[i] * power)


@quick
def read_one(text, start, end, inputs, U, tape):
    """A gated recurrent unit's walk over one address. The tape keeps all of its steps."""
    steps = min(end - start, LONGEST)
    a, g = np.empty(3 * CELLS, np.float32), np.empty(3 * CELLS, np.float32)
    bits = g.view(np.int32)
    tape[0, 0] = 0
    for t in range(steps):
        h = tape[t, 0]
        a[:] = inputs[text[start + t] & 127]
        for k in range(CELLS):
            for i in range(2 * CELLS):
                a[i] += U[k, i] * h[k]
        squash(a[: 2 * CELLS], g[: 2 * CELLS], bits[: 2 * CELLS])
        for k in range(CELLS):
            kept = g[CELLS + k] * h[k]
            for i in range(CELLS):
                a[2 * CELLS + i] += U[k, 2 * CELLS + i] * kept
        for i in range(2 * CELLS, 3 * CELLS):
            a[i] *= np.float32(2)
        squash(a[2 * CELLS :], g[2 * CELLS :], bits[2 * CELLS :])
        for i in range(CELLS):
            # tanh(x) from the same curve
            new = np.float32(2) * g[2 * CELLS + i] - np.float32(1)
            tape[t + 1, 0, i] = h[i] + g[i] * (new - h[i])
            tape[t + 1, 1, i], tape[t + 1, 2, i], tape[t + 1, 3, i] = g[i], g[CELLS + i], new
    return steps


@quick
def walk_back(text, start, steps, U, tape, d, to_inputs, to_U):
    """The slopes, from the last letter to the first."""
    one = np.float32(1)
    a = np.empty(3 * CELLS, np.float32)
    for t in range(steps, 0, -1):
        h, z, r, new = tape[t - 1, 0], tape[t, 1], tape[t, 2], tape[t, 3]
        for i in range(CELLS):
            a[2 * CELLS + i] = d[i] * z[i] * (one - new[i] * new[i])
            a[i] = d[i] * (new[i] - h[i]) * z[i] * (one - z[i])
        for k in range(CELLS):
            s = np.float32(0)
            for i in range(CELLS):
                s += U[k, 2 * CELLS + i] * a[2 * CELLS + i]
            a[CELLS + k] = s * h[k] * r[k] * (one - r[k])
            d[k] = d[k] * (one - z[k]) + s * r[k]
        for k in range(CELLS):
            s = np.float32(0)
            for i in range(2 * CELLS):
                s += U[k, i] * a[i]
                to_U[k, i] += a[i] * h[k]
            d[k] += s
            for i in range(CELLS):
                to_U[k, 2 * CELLS + i] += a[2 * CELLS + i] * h[k] * r[k]
        for i in range(3 * CELLS):
            to_inputs[text[start + t - 1] & 127, i] += a[i]


@njit(parallel=True, fastmath=True)
def batch(text, edges, bad, rows, inputs, U, v, c):
    to_inputs = np.zeros((PARTS, LETTERS, 3 * CELLS), np.float32)
    to_U = np.zeros((PARTS, CELLS, 3 * CELLS), np.float32)
    to_v = np.zeros((PARTS, CELLS + 1), np.float32)
    for p in prange(PARTS):
        tape = np.zeros((LONGEST + 1, 4, CELLS), np.float32)
        d = np.empty(CELLS, np.float32)
        for i in rows[p::PARTS]:
            steps = read_one(text, edges[i], edges[i + 1], inputs, U, tape)
            s = c
            for k in range(CELLS):
                s += v[k] * tape[steps, 0, k]
            off = np.float32(1) / (np.float32(1) + np.exp(-s)) - np.float32(bad[i])
            for k in range(CELLS):
                to_v[p, k] += off * tape[steps, 0, k]
                d[k] = off * v[k]
            to_v[p, CELLS] += off
            walk_back(text, edges[i], steps, U, tape, d, to_inputs[p], to_U[p])
    return to_inputs, to_U, to_v


@njit(parallel=True, fastmath=True)
def read_all(text, edges, inputs, U, v, c):
    out = np.empty(len(edges) - 1, np.float32)
    for p in prange(64):
        tape = np.zeros((LONGEST + 1, 4, CELLS), np.float32)
        for i in range(p, len(out), 64):
            steps = read_one(text, edges[i], edges[i + 1], inputs, U, tape)
            s = c
            for k in range(CELLS):
                s += v[k] * tape[steps, 0, k]
            out[i] = s
    return out


def as_text(addresses):
    """All addresses in one run of bytes, and where each begins."""
    raw = [address.encode() for address in addresses]
    return np.frombuffer(b"".join(raw), "u1"), np.cumsum([0] + [len(r) for r in raw])


def scores(parts, text, edges):
    """How much like phishing each address looks."""
    letters, W, b, U, v = parts
    return read_all(text, edges, letters @ W + b, U, v[:-1], v[-1])


def slopes(parts, text, edges, bad, rows):
    letters, W, b, U, v = parts
    to_inputs, to_U, to_v = batch(text, edges, bad, rows, letters @ W + b, U, v[:-1], v[-1])
    to_inputs = to_inputs.sum(axis=0)
    found = to_inputs @ W.T, letters.T @ to_inputs, to_inputs.sum(axis=0), to_U.sum(axis=0)
    return [g / len(rows) for g in (*found, to_v.sum(axis=0))]


def reader(bad_ones, good_ones, passes=5, size=512, rate=0.01, seed=0):
    """Train on both lists with Adam, in steps that get smaller."""
    rng = np.random.default_rng(seed)
    text, edges = as_text([*bad_ones, *good_ones])
    bad = np.arange(len(edges) - 1) < len(bad_ones)
    square = [np.linalg.qr(rng.normal(size=(CELLS, CELLS)))[0] for _ in range(3)]
    parts = [
        rng.normal(0, 0.1, (LETTERS, WIDE)),
        rng.normal(0, WIDE**-0.5, (WIDE, 3 * CELLS)),
        np.zeros(3 * CELLS),
        np.concatenate(square, axis=1),
        np.zeros(CELLS + 1),
    ]
    parts = [np.ascontiguousarray(p, "f4") for p in parts]
    mean, squares = [np.zeros_like(p) for p in parts], [np.zeros_like(p) for p in parts]
    steps = passes * (len(bad) // size)
    order = np.concatenate(
        [rng.permutation(len(bad))[: steps // passes * size] for _ in range(passes)]
    )
    for t in range(1, steps + 1):
        found = slopes(parts, text, edges, bad, order[(t - 1) * size : t * size])
        length = sum((g * g).sum() for g in found) ** 0.5
        for p, g, m, s in zip(parts, found, mean, squares, strict=True):
            g = g / max(1, length)
            m += 0.1 * (g - m)
            s += 0.001 * (g * g - s)
            step = m / (1 - 0.9**t) / (np.sqrt(s / (1 - 0.999**t)) + 1e-8)
            p -= rate * (1 - t / steps) * step
    return parts
```

## Train it

<sub>**kind** python</sub>

```python
# @name Train it
# @timeout 3600
# Of the harmless addresses it learns from three fifths. One fifth sets the bar for the score, and
# one fifth is kept for the test.
fifth = len(harmless) // 5
to_set, to_test, to_learn = harmless[:fifth], harmless[fifth : 2 * fifth], harmless[2 * fifth :]
network_parts = reader(phishing, to_learn)
MODEL_BITS = 32 * sum(p.size for p in network_parts)
pd.DataFrame([{"numbers in it": MODEL_BITS // 32, "MB": MODEL_BITS / 8e6}])
```

**Output**

| numbers in it | MB |
| --- | --- |
| 6465 | 0.02586 |

## Bloom filters, plain and learned

<sub>**kind** python</sub>

```python
# @name Bloom filters, plain and learned
import time

import numba


@njit
def spread(text, start, end):
    """Two whole numbers out of an address, as if at random."""
    h = np.uint64(0xCBF29CE484222325)
    for i in range(start, end):
        h = (h ^ np.uint64(text[i])) * np.uint64(0x100000001B3)
    a = mixed(h)
    return a, mixed(a ^ np.uint64(0x9E3779B97F4A7C15)) | np.uint64(1)


@njit
def fill(bits, tests, text, edges):
    for i in range(len(edges) - 1):
        a, b = spread(text, edges[i], edges[i + 1])
        for k in range(tests):
            bits[(a + np.uint64(k) * b) % np.uint64(len(bits))] = True


@njit
def ask(bits, tests, text, edges):
    found = np.ones(len(edges) - 1, np.bool_)
    for i in range(len(found)):
        a, b = spread(text, edges[i], edges[i + 1])
        for k in range(tests):
            if not bits[(a + np.uint64(k) * b) % np.uint64(len(bits))]:
                found[i] = False
                break
    return found


def bloom(addresses, rate):
    """The smallest filter that says yes to all of these, and wrongly to this share of others."""
    sizes = {k: int(-k * len(addresses) / np.log(1 - rate ** (1 / k))) + 1 for k in range(1, 40)}
    tests = min(sizes, key=sizes.get)
    # One byte a bit while it runs, for speed. Its size is counted in bits.
    bits = np.zeros(sizes[tests], bool)
    fill(bits, tests, *as_text(addresses))
    return bits, tests


def microseconds(work, text, edges, times=3):
    """How long an address takes on one core."""
    taken = []
    numba.set_num_threads(1)
    for _ in range(times):
        start = time.perf_counter()
        work(text, edges)
        taken.append((time.perf_counter() - start) / (len(edges) - 1) * 1e6)
    numba.set_num_threads(numba.config.NUMBA_NUM_THREADS)
    return min(taken)


score = {
    name: scores(network_parts, *as_text(some))
    for name, some in (("phishing", phishing), ("set", to_set), ("test", to_test), ("links", links))
}
others = {"test": to_test, "links": links}
network_takes = microseconds(lambda *some: scores(network_parts, *some), *as_text(to_test))
rows = []
for rate in (0.05, 0.01, 0.001):
    plain_bits, plain_tests = bloom(phishing, rate)
    # Half of the false positives may come from the network, half from the filter behind it.
    bar = np.quantile(score["set"], 1 - rate / 2)
    missed = phishing[score["phishing"] <= bar]
    bits, tests = bloom(missed, rate / 2)
    if not (ask(bits, tests, *as_text(missed)).all()):
        raise ValueError("a phishing address was let through")
    wrong = {
        name: ((score[name] > bar) | ask(bits, tests, *as_text(some))).mean()
        for name, some in others.items()
    }
    plain_wrong = {
        name: ask(plain_bits, plain_tests, *as_text(some)).mean() for name, some in others.items()
    }
    rows.append(
        {
            "target, %": 100 * rate,
            "plain filter, MB": len(plain_bits) / 8e6,
            "learned, MB": (MODEL_BITS + len(bits)) / 8e6,
            "smaller by, %": 100 * (1 - (MODEL_BITS + len(bits)) / len(plain_bits)),
            "phishing it misses, %": 100 * len(missed) / len(phishing),
            "plain, wrong on the test, %": 100 * plain_wrong["test"],
            "learned, wrong on the test, %": 100 * wrong["test"],
            "plain, wrong on Hacker News, %": 100 * plain_wrong["links"],
            "learned, wrong on Hacker News, %": 100 * wrong["links"],
            "plain, µs an address": microseconds(
                lambda *some, bits=plain_bits, tests=plain_tests: ask(bits, tests, *some),
                *as_text(to_test),
            ),
            "network, µs an address": network_takes,
        }
    )
filters = pd.DataFrame(rows).round({"target, %": 6}).set_index("target, %")
filters.round(3).reset_index()
```

**Output**

| target, % | plain filter, MB | learned, MB | smaller by, % | phishing it misses, % | plain, wrong on the test, % | learned, wrong on the test, % | plain, wrong on Hacker News, % | learned, wrong on Hacker News, % | plain, µs an address | network, µs an address |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 0.36 | 0.111 | 69.06 | 19.3 | 5.02 | 4.865 | 4.82 | 6.817 | 0.121 | 20.54 |
| 1 | 0.552 | 0.252 | 54.45 | 35.53 | 1.002 | 0.956 | 0.994 | 2.188 | 0.132 | 20.54 |
| 0.1 | 0.828 | 0.586 | 29.21 | 61.49 | 0.117 | 0.118 | 0.073 | 0.297 | 0.148 | 20.54 |

## Next to the paper

A claim with several parts holds *in part* if some of them do.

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


SETS = ["longitudes", "edit times", "log-normal"]
FAR = "longitudes, 100 far away"
RECIPE = "log-normal, up to a billion"
apart, together = [
    best[best["lookups"] == lookups].set_index("keys")
    for lookups in ("one at a time", "overlapping")
]


def listed(some, digits=1, unit=""):
    return ", ".join(f"{name} {value:.{digits}f}{unit}" for name, value in some.items())


def times_smaller(some):
    return ", ".join(
        f"{name} {value:.0f} times" if value > 0 else f"{name} none is as fast"
        for name, value in some.items()
    )


def fewer_or_more(some):
    return ", ".join(
        f"{name} {abs(value):.0f}% {'fewer' if value > 0 else 'more'}"
        if abs(value) >= 0.5
        else f"{name} the same"
        for name, value in some.items()
    )


gain, small = apart["learned over B-tree"], apart["times as small"]
hybrid_share, fewer = hybrids["share of the B-tree's time"], hashes["fewer, %"]
saved, wrong = filters["smaller by, %"], filters["learned, wrong on the test, %"]

claims = pd.DataFrame(
    [
        (
            "A learned index finds a key 1.8 to 3.2 times as fast as the best B-tree",
            "one lookup at a time: "
            + listed(gain[SETS], 2)
            + " times; overlapping: "
            + listed(together["learned over B-tree"][SETS], 2),
            word(gain[SETS] >= 1.5),
        ),
        (
            "It can be ten to a hundred times smaller than the B-tree and still be faster",
            "the smallest that is as fast is smaller by: " + times_smaller(small[SETS]),
            word(small[SETS] >= 10),
        ),
        (
            "Where the keys are hard to learn a B-tree takes over, so it is never worse than one",
            "share of the B-tree's time: " + listed(hybrid_share[SETS], 2),
            word([(hybrid_share[SETS] <= 1.1).all()]),
        ),
        (
            "As a hash function, a model leaves 77.5%, 30.0% and 26.7% fewer keys without a slot "
            "of their own",
            "next to a random hash: " + fewer_or_more(fewer[[*SETS, RECIPE]]),
            word(fewer[[*SETS, RECIPE]] >= [38, 15, 13, 13]),
        ),
        (
            "A Bloom filter behind a small network is 36% smaller at 1% false positives, and 15% "
            "at 0.1%",
            f"{saved[1.0]:.0f}% smaller at 1% and {saved[0.1]:.0f}% at 0.1%; false positives on "
            f"other addresses {wrong[1.0]:.2f}% and {wrong[0.1]:.2f}%",
            word(
                [
                    saved[1.0] >= 18 and wrong[1.0] <= 1.2,
                    saved[0.1] >= 7.5 and wrong[0.1] <= 0.12,
                ]
            ),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
```

**Output**

| the paper says | here | verdict |
| --- | --- | --- |
| A learned index finds a key 1.8 to 3.2 times as fast as the best B-tree | one lookup at a time: longitudes 1.17, edit times 1.01, log-normal 1.75 times; overlapping: longitudes 1.44, edit times 1.30, log-normal 2.01 | in part |
| It can be ten to a hundred times smaller than the B-tree and still be faster | the smallest that is as fast is smaller by: longitudes 11 times, edit times 3 times, log-normal 13 times | in part |
| Where the keys are hard to learn a B-tree takes over, so it is never worse than one | share of the B-tree's time: longitudes 0.82, edit times 0.92, log-normal 0.59 | holds |
| As a hash function, a model leaves 77.5%, 30.0% and 26.7% fewer keys without a slot of their own | next to a random hash: longitudes 3% more, edit times 24% more, log-normal the same, log-normal, up to a billion 58% fewer | in part |
| A Bloom filter behind a small network is 36% smaller at 1% false positives, and 15% at 0.1% | 54% smaller at 1% and 29% at 0.1%; false positives on other addresses 0.96% and 0.12% | holds |

## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. What differs from the
paper, and what was settled later:

- None of its data is public. Ours are 5 to 50 million keys, where the paper has 190 to 200 million,
  so more of a B-tree fits in the processor's own memory here. With 50 times as many keys, the gain
  did not grow.
- The code is Python compiled with Numba, not the paper's C++, and the same search is in every
  index. The time is the better of two ways to search.
- One lookup at a time is what our list says, and what the first claim is judged by. If lookups
  overlap, the gain is larger, but still one set of three passes.
- Timings wander. So all indexes are timed in turn, in five rounds, and the median counts. One at a
  time, the learned index still lost a round to the B-tree on longitudes and on edit times.
- A review after the first results changed how things are measured, not the marks. The timing in
  rounds came from it. The hybrid's small B-trees now have the page size that is best for the set.
  Before, the hybrid took 1.3 times as long as the B-tree on edit times, and that claim did not
  hold. The size is now next to the smallest B-tree within 5% of the fastest, not the fastest: it
  was 21 and 52 times smaller, and is 11 and 13. The verdict on size is the same.
- Our log-normal keys are spread over 2 to the power of 50, so that 50 million of them differ. The
  paper scales its own to a billion. Hashing was first tried on ours alone, where the model gains
  nothing. The paper's recipe was added after that, and it turns the verdict from *does not hold* to
  *in part*.
- The addresses are another list than the paper's, from Google, and may be easier to tell apart.

## The main claims, tested

<sub>**kind** python</sub>

```python
# @name The main claims, tested
NOTHING = ("", "not tested")
own = [*zip(claims["here"], claims["verdict"], strict=True)]
over_table = apart["learned over plain table"][SETS]
UNSEEN = "edit times, last tenth not seen"

MAIN = [
    (
        "A learned index finds keys faster than a B-tree made for the processor's cache",
        "abstract, section 3.7; its figure 4",
        own[0],
        (
            "against a plain table on the key's leading bits, no larger: "
            + listed(over_table, 2)
            + " times as fast",
            word([(over_table >= 1.1).sum() >= 2]),
        ),
    ),
    (
        "It is at least ten times smaller",
        "abstract, section 3.7; its figure 4",
        own[1],
        (
            "smaller by: " + times_smaller(small[[FAR]]),
            word([small[FAR] >= 10]),
        ),
    ),
    (
        "A hybrid is never worse than a B-tree",
        "section 3.3",
        own[2],
        (
            f"with 100 keys far away: {hybrid_share[FAR]:.2f} of the B-tree's time",
            word([hybrid_share[FAR] <= 1.1]),
        ),
    ),
    (
        "A model makes a better hash function, with fewer keys that share a slot",
        "section 4.2; its figure 8",
        own[3],
        (
            "next to a random hash: " + fewer_or_more(fewer[[UNSEEN]]),
            word([fewer[UNSEEN] > 0]),
        ),
    ),
    (
        "A learned Bloom filter needs less memory",
        "section 5.2; its figure 10",
        own[4],
        (
            "links on Hacker News, at a target of 1%: "
            f"{filters.loc[1.0, 'learned, wrong on Hacker News, %']:.2f}% taken for phishing",
            word([filters.loc[1.0, "learned, wrong on Hacker News, %"] <= 2]),
        ),
    ),
    (
        "For keys that are texts the gain is smaller",
        "section 3.7.2; its figure 6",
        NOTHING,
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
| A learned index finds keys faster than a B-tree made for the processor's cache | abstract, section 3.7; its figure 4 | one lookup at a time: longitudes 1.17, edit times 1.01, log-normal 1.75 times; overlapping: longitudes 1.44, edit times 1.30, log-normal 2.01 | in part | against a plain table on the key's leading bits, no larger: longitudes 1.24, edit times 1.00, log-normal 2.22 times as fast | holds |
| It is at least ten times smaller | abstract, section 3.7; its figure 4 | the smallest that is as fast is smaller by: longitudes 11 times, edit times 3 times, log-normal 13 times | in part | smaller by: longitudes, 100 far away 11 times | holds |
| A hybrid is never worse than a B-tree | section 3.3 | share of the B-tree's time: longitudes 0.82, edit times 0.92, log-normal 0.59 | holds | with 100 keys far away: 0.81 of the B-tree's time | holds |
| A model makes a better hash function, with fewer keys that share a slot | section 4.2; its figure 8 | next to a random hash: longitudes 3% more, edit times 24% more, log-normal the same, log-normal, up to a billion 58% fewer | in part | next to a random hash: edit times, last tenth not seen 40% more | does not hold |
| A learned Bloom filter needs less memory | section 5.2; its figure 10 | 54% smaller at 1% and 29% at 0.1%; false positives on other addresses 0.96% and 0.12% | holds | links on Hacker News, at a target of 1%: 2.19% taken for phishing | does not hold |
| For keys that are texts the gain is smaller | section 3.7.2; its figure 6 |  | not tested |  | not tested |

## Use it

- **Your own keys.** `learned(keys, kind, first_model(kind, keys), 1_000)` builds an index over
  sorted whole numbers, and `in_learned` looks a key up. It cannot take new keys. Later designs
  can, such as [ALEX](https://arxiv.org/abs/1905.08898).
- **Time it the way you will use it.** A loop over many keys flatters every index, and learned ones
  most.
- **Try a table of leading bits first.** If your keys are spread fairly evenly, it is a few lines,
  and there is nothing to train.
- **Look at your keys before you hash with a model.** It helps if they come in runs, such as numbers
  given out one after another. If they look like random draws, no model can beat chance: the gaps
  between them are random too.
- **Test a learned Bloom filter on what it will be asked,** not on more of what it learned from.
- **Cite the paper** for the idea: Kraska, Beutel, Chi, Dean and Polyzotis, *The Case for Learned
  Index Structures*, SIGMOD 2018. That waiting costs learned indexes most is in Marcus and others,
  [*Benchmarking Learned Indexes*](https://arxiv.org/abs/2006.12804), and when a model hashes better
  is in Sabek and others,
  [*When Are Learned Models Better Than Hash Functions?*](https://arxiv.org/abs/2107.01464) Cite
  this notebook for the check.

*Data: © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, as
[linked by Wikimedia](https://huggingface.co/datasets/wikimedia/linked-openstreetmap-wikidata-wikipedia-wikivoyage);
[Federated Phishing URLs](https://huggingface.co/datasets/flwrlabs/fed-phishing-urls); and
[Hacker News](https://huggingface.co/datasets/open-index/hacker-news) links of January 2024.*
