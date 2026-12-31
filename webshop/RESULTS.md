# WebShop, rebuilt

Shunyu Yao, Howard Chen, John Yang and Karthik Narasimhan, NeurIPS 2022
([paper](https://arxiv.org/abs/2207.01206)).

"I need a long clip-in hair extension which is natural looking, and price lower than 30 dollars."
Can a program go to a web shop, search, read, choose and buy the right thing? *WebShop: Towards
Scalable Real-World Web Interaction with Grounded Language Agents* built a shop to find out, with
1.18 million real products and 12,087 instructions written by people. Many tests of programs that
use the web came after it.

This notebook builds the shop again, with its search engine, its pages and its score, and sends in
the authors' own trained shoppers. Then it sends in a shopper of a few lines of code.

**What came out**

- The shop is the same. The paper's simple rule, buy the first result, gets exactly the right thing
  in 9.6% of 500 trips, as in the paper. Its score is 46.5, and 45.6 in the paper.
- So are the trained shoppers. The one that learned from people buys the right thing in 30.0% of
  trips (paper 29.1%). After learning from rewards too, it is 27.8% (paper 28.7%) with a higher
  score. All six claims that could be tested here hold.
- What goes wrong most is the choice on a product's page, such as a color or a size. The trained
  shoppers get 40 to 44% of those right.
- **A few lines of code do better than the trained shoppers** *(not in the paper)*. They open the
  first ten results, count the words that each shares with the instruction, and press the choices
  that it names. That buys the right thing in 47.0% of trips, close to the average person in the
  paper, who gets 50%. It does look at far more pages, 24 a trip against 9.
- **A small shop is an easier one** *(not in the paper)*. With 1,000 other products in place of all,
  the few lines of code go from 47 to 70%, and the trained shopper from 30 to 36%. The
  authors also give out a small shop, and scores from such a shop do not compare with those from the
  whole one.

The paper says that choosing is what holds shoppers back, and it is right. One that never chooses
wrong succeeds in 84% of trips with the plainest search. The few lines of code show that much of the
gap could be had by looking at more products and matching words.

Not tested: how well people do, a shopper that knows no language beforehand, and shopping on Amazon
and eBay.

Press **Run All**. The first run downloads 7 GB, most of it the products, and needs about 6 GB of
memory. It takes about an hour on four cores.

## The shop

The authors copied 1,181,430 products from Amazon: title, description, bullet points, prices and
choices such as color and size. The file has 5.5 GB. It is downloaded once and read in pieces.

Their search engine is Lucene, the one inside many real shops. It ranks by BM25: a word counts for
more when few products have it, and for less in a long text. Here it is again in NumPy, with the
same way to cut words and the same settings. Only the words that somebody will search for are
indexed, which keeps it to about four gigabytes of memory.

## The shop, all of it

<sub>**kind** python</sub>

```python
# @name The shop, all of it
# @timeout 7200
import hashlib
from pathlib import Path
from urllib.request import urlopen

import orjson

HUB = "https://huggingface.co/datasets/YWZBrandon/webshop-data/resolve/"
PRODUCTS = HUB + "ce990fff5aee388db2706f07820c578ab68e0453/items_shuffle.json"
DIGEST = "2ef591d65df3af89e972ab72468eb82cbf124d876552d9f3678667edd620a6c8"
BETWEEN = b'}, {"name": "'


def whole_shop():
    """The file with every product, 5.5 GB. It is downloaded once and kept beside the notebook,
    since `@fetch` takes files of up to 2 GB."""
    path = Path("items_shuffle.json").absolute()
    if not path.exists():
        part, digest = path.with_suffix(".part"), hashlib.sha256()
        with urlopen(PRODUCTS) as page, open(part, "wb") as out:
            while piece := page.read(1 << 22):
                digest.update(piece)
                out.write(piece)
        if digest.hexdigest() != DIGEST:
            raise ValueError("the file of products is not the one this notebook was written for")
        part.rename(path)
    return path


def raw_products(path, piece=1 << 26):
    """Every product in the file, one at a time, with where it starts and ends. The file is one long
    list, so it is read in pieces and never held whole."""
    with open(path, "rb") as file:
        file.seek(1)
        held, base, start, more = b"", 1, 0, True
        while more:
            more = file.read(piece)
            held, base, start = held[start:] + more, base + start, 0
            while (end := held.find(BETWEEN, start)) >= 0:
                yield base + start, base + end + 1, orjson.loads(held[start : end + 1])
                start = end + 3
        yield base + start, base + len(held) - 1, orjson.loads(held[start:-1])


f"{whole_shop().stat().st_size / 1e9:.1f} GB"
```

```json title="Output"
"5.5 GB"
```

## Its search engine

<sub>**kind** python</sub>

```python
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
```

## What people asked for

Workers were shown a product and wrote down what a buyer of it might say. That gave 12,087
instructions. After the authors' own shuffle, the first 500 are the test, so these are the same 500
as in the paper.

An upper limit on the price is added to each. The authors draw it by chance and did not keep their
draw, so the limits here are drawn again in the same way.

## What people asked for

<sub>**kind** python</sub>

```python
# @name What people asked for
# @fetch asked_file https://huggingface.co/datasets/YWZBrandon/webshop-data/resolve/ce990fff5aee388db2706f07820c578ab68e0453/items_human_ins.json
# @timeout 1800
import json
import random

with open(asked_file) as file:
    asked = json.load(file)


def fee(product):
    """The prices the shop shows, one or two, and 100 dollars where there is none."""
    given = product.get("pricing")
    if not given:
        return [100.0]
    return [float(re.sub(r"[^\d.]", "", part)) for part in given.split("$")[1:]][:2]


def price(product):
    """What a product costs: with two prices, somewhere between them, always the same place."""
    given = fee(product)
    return given[0] if len(given) == 1 else random.Random(product["asin"]).uniform(*given)


goals, seen, count = [], set(), 0
for _, _, product in raw_products(whole_shop()):
    asin = product["asin"]
    if asin == "nan" or len(asin) > 10 or asin in seen:
        continue
    seen.add(asin)
    count += 1
    for n, person in enumerate(asked.get(asin, [])):
        if not person["instruction_attributes"]:
            continue
        above = [10.0 * k for k in range(1, 100) if 10.0 * k > price(product)][:4]
        most = max(random.Random(f"{asin} {n}").sample(above, 2)) if len(above) > 1 else 1e6
        limit = f", and price lower than {most:.2f} dollars" if len(above) > 1 else ""
        goals.append(
            {
                "place": count - 1,
                "asin": asin,
                "text": person["instruction"].strip(".") + limit,
                "attributes": person["instruction_attributes"],
                "options": person["instruction_options"],
                "most": most,
                "name": product["name"],
                "query": product["query"].lower().strip(),
                "category": product["product_category"],
            }
        )

# The authors' own shuffle, so these are their 500 test instructions.
random.seed(233)
random.shuffle(goals)
people, goals = len(goals), goals[:500]
print(f"{count:,} products, {people:,} instructions, of which {len(goals)} are for the test")
goals[0]["text"]
```

```json title="Output"
"i need a long clip-in hair extension which is natural looking, and price lower than 30.00 dollars"
```

```text title="stdout"
1,181,430 products, 12,087 instructions, of which 500 are for the test
```

## The trained shopper, without PyTorch

The authors trained two networks on 1,012 shopping trips by people. *BART* reads the instruction
and writes a search. *BERT* reads a page and each button on it, and says which one to press. Both
are used here with the authors' own weights, so nothing is trained. They are written out in JAX, in
about 150 lines, which keeps the download small and runs on a plain processor.

## The authors' trained shoppers, read into JAX

<sub>**kind** python</sub>

```python
# @name The authors' trained shoppers, read into JAX
# @timeout 1800
import pickle
import threading
import zipfile
from collections import OrderedDict

import jax
import jax.numpy as jnp
from tokenizers import Tokenizer


def rebuild(numbers, offset, size, stride, *_):
    step = [s * numbers.itemsize for s in stride]
    return np.lib.stride_tricks.as_strided(numbers[offset:], size, step)


class Weights(pickle.Unpickler):
    """Reads the arrays in a PyTorch file without PyTorch, and refuses to load anything else."""

    ALLOWED = {
        ("collections", "OrderedDict"): OrderedDict,
        ("torch._utils", "_rebuild_tensor_v2"): rebuild,
        ("torch", "FloatStorage"): np.float32,
        ("torch", "LongStorage"): np.int64,
    }

    def __init__(self, path):
        self.zip = zipfile.ZipFile(path)
        self.root = self.zip.namelist()[0].split("/")[0]
        super().__init__(self.zip.open(f"{self.root}/data.pkl"))

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"this file asks for {module}.{name}")
        return self.ALLOWED[module, name]

    def persistent_load(self, saved):
        _, kind, key, *_ = saved
        return np.frombuffer(self.zip.read(f"{self.root}/data/{key}"), kind)

    def read(self):
        return {name: jnp.asarray(value) for name, value in self.load().items()}


def linear(w, name, x):
    return x @ w[f"{name}.weight"].T + w.get(f"{name}.bias", 0)


def normed(w, name, x, eps):
    x = x - x.mean(axis=-1, keepdims=True)
    x = x / jnp.sqrt((x**2).mean(axis=-1, keepdims=True) + eps)
    return x * w[f"{name}.weight"] + w[f"{name}.bias"]


def attend(ask, tell, give, shown, heads=12):
    """Each word looks at the words it is shown."""
    ask, tell, give = (x.reshape(*x.shape[:2], heads, -1) for x in (ask, tell, give))
    score = jnp.einsum("bqhd,bkhd->bhqk", ask, tell) / jnp.sqrt(ask.shape[-1])
    share = jax.nn.softmax(jnp.where(shown, score, -1e30), axis=-1)
    return jnp.einsum("bhqk,bkhd->bqhd", share, give).reshape(*ask.shape[:2], -1)


def bert(w, ids, real):
    """BERT base: what each word means where it stands."""
    e = "bert.embeddings"
    x = w[f"{e}.word_embeddings.weight"][ids] + w[f"{e}.token_type_embeddings.weight"][0]
    x = x + w[f"{e}.position_embeddings.weight"][: ids.shape[1]]
    x = normed(w, f"{e}.LayerNorm", x, 1e-12)
    for n in range(12):
        at = f"bert.encoder.layer.{n}"
        three = (linear(w, f"{at}.attention.self.{part}", x) for part in ("query", "key", "value"))
        seen = attend(*three, real[:, None, None])
        seen = linear(w, f"{at}.attention.output.dense", seen)
        x = normed(w, f"{at}.attention.output.LayerNorm", x + seen, 1e-12)
        more = jax.nn.gelu(linear(w, f"{at}.intermediate.dense", x), approximate=False)
        more = linear(w, f"{at}.output.dense", more)
        x = normed(w, f"{at}.output.LayerNorm", x + more, 1e-12)
    return x


understand = jax.jit(bert)


@jax.jit
def judge(w, page, page_real, x, button_real, wide):
    """A score for each button on a page, from what BERT makes of the page and of each button.
    `wide` is how many words the longest button has."""
    if "image_linear.bias" in w:
        # It also takes a picture, and gets a blank one, as it did for pages that have none.
        page = jnp.concatenate([w["image_linear.bias"][None, None], page], axis=1)
        page_real = jnp.concatenate([page_real[:, :1], page_real], axis=1)
    match = x @ w["attn.input_linear.weight"].T + (page @ w["attn.memory_linear.weight"].T)[..., 0]
    match = match + (x * w["attn.dot_scale"]) @ page[0].T
    match = jnp.where(page_real[:, None], match, -1e30)
    read = jax.nn.softmax(match, axis=-1) @ page[0]
    # The original also counts the blanks that fill short buttons up to the longest one.
    inside = jnp.arange(x.shape[1]) < wide
    main = jax.nn.softmax(jnp.where(inside, match.max(axis=-1), -1e30), axis=-1)
    main = jnp.einsum("bk,bkd->bd", main, x)[:, None]
    x = jnp.concatenate([x, read, x * read, main * read], axis=-1)
    x = jax.nn.relu(linear(w, "linear_1", x))
    x = (x * button_real[..., None]).sum(axis=1) / button_real.sum(axis=1, keepdims=True)
    return linear(w, "linear_2", x)[:, 0]


def tidy(text):
    text = text.lower().replace('"', "").replace("'", "").strip()
    return text.replace("[sep]", "[SEP]")


class Chooser(threading.local):
    """Reads a page and its buttons, and gives the chance that a person would press each. Every
    thread has one of its own, with the pages and buttons that it has just read."""

    def __init__(self, weights, words):
        self.weights = Weights(weights).read()
        self.pages, self.buttons = OrderedDict(), OrderedDict()
        self.words = Tokenizer.from_file(str(words))
        self.words.no_padding()
        self.words.enable_truncation(512, direction="left")
        self.words.add_special_tokens(
            ["[button]", "[button_]", "[clicked button]", "[clicked button_]"]
        )

    def ids(self, text):
        return self.words.encode(tidy(text)).ids

    def page(self, text):
        if text not in self.pages:
            some = self.ids(text)
            row = np.zeros((1, -(-len(some) // 64) * 64), np.int32)
            row[0, : len(some)] = some
            self.pages[text] = understand(self.weights, row, row > 0), row > 0
            if len(self.pages) > 100:
                self.pages.popitem(last=False)
        return self.pages[text]

    def understood(self, texts):
        """What BERT makes of each button. Most of them come again, so they are kept for a while."""
        rows = {text: self.ids(text) for text in texts}
        wide = max(map(len, rows.values()))
        size = -(-wide // 16) * 16
        new = [t for t in rows if t not in self.buttons or len(self.buttons[t]) < size]
        for start in range(0, len(new), 4):
            some = new[start : start + 4]
            # Always four rows, so that JAX meets few sizes and compiles seldom.
            block = np.zeros((4, size), np.int32)
            block[:, 0] = 101
            for row, text in zip(block, some, strict=False):
                row[: len(rows[text])] = rows[text]
            for text, one in zip(
                some, np.asarray(understand(self.weights, block, block > 0)), strict=False
            ):
                self.buttons[text] = one
        x = np.zeros((-(-len(texts) // 8) * 8, size, 768), np.float32)
        real = np.zeros(x.shape[:2], bool)
        real[:, 0] = True
        for n, text in enumerate(texts):
            x[n], real[n] = self.buttons[text][:size], np.arange(size) < len(rows[text])
            self.buttons.move_to_end(text)
        while len(self.buttons) > 2000:
            self.buttons.popitem(last=False)
        return x, real, wide

    def __call__(self, page, buttons):
        score = judge(self.weights, *self.page(page), *self.understood(buttons))[: len(buttons)]
        return np.asarray(jax.nn.softmax(score), float)
```

### What it types

For each instruction BART writes the five likeliest searches. A shopper takes any of the five, as in
the paper.

## What the trained shopper types

<sub>**kind** python</sub>

```python
# @name What the trained shopper types
# @fetch asker_file https://huggingface.co/webshop/il_search_bart/resolve/982e94251ef9e9da0a7d35b10011866bbc94adf6/pytorch_model.bin
# @fetch bart_words https://huggingface.co/facebook/bart-large/resolve/cb48c1365bd826bd521f650dc2e0940aee54720c/tokenizer.json
# @timeout 7200
import pandas as pd


def bart_layer(w, at, x, looks):
    """One layer. `looks` holds, for each look around: its name, what to look at, and what of it is
    shown."""

    def part(name, x):
        return linear(w, f"{at}.{name}_proj", x)

    for name, (keys, values), shown in looks:
        seen = attend(part(f"{name}.q", x), keys, values, shown)
        x = normed(w, f"{at}.{name}_layer_norm", x + part(f"{name}.out", seen), 1e-5)
    more = jax.nn.gelu(linear(w, f"{at}.fc1", x), approximate=False)
    return normed(w, f"{at}.final_layer_norm", x + linear(w, f"{at}.fc2", more), 1e-5)


def to_look_at(w, at, x):
    return tuple(linear(w, f"{at}.{part}_proj", x) for part in "kv")


def bart_start(w, side, ids, places):
    x = w["model.shared.weight"][ids] + w[f"model.{side}.embed_positions.weight"][2 + places]
    return normed(w, f"model.{side}.layernorm_embedding", x, 1e-5)


@jax.jit
def bart_read(w, ids, real):
    """The instruction, as the layers of the writing half will look at it."""
    x = bart_start(w, "encoder", ids, jnp.arange(ids.shape[1]))
    for n in range(6):
        at = f"model.encoder.layers.{n}"
        x = bart_layer(w, at, x, [("self_attn", to_look_at(w, f"{at}.self_attn", x), real)])
    return [to_look_at(w, f"model.decoder.layers.{n}.encoder_attn", x) for n in range(6)]


@jax.jit
def bart_next(w, word, place, past, read, real):
    """How likely each word is to come next, after one more `word` in each row."""
    x = bart_start(w, "decoder", word[:, None], place)
    before, now = jnp.arange(past[0][0].shape[1]) <= place, []
    for n in range(6):
        at = f"model.decoder.layers.{n}"
        new = to_look_at(w, f"{at}.self_attn", x)
        mine = tuple(old.at[:, place].set(one[:, 0]) for old, one in zip(past[n], new, strict=True))
        text = tuple(jnp.broadcast_to(one, (len(word), *one.shape[1:])) for one in read[n])
        x = bart_layer(w, at, x, [("self_attn", mine, before), ("encoder_attn", text, real)])
        now.append(mine)
    score = x[:, 0] @ w["model.shared.weight"].T + w["final_logits_bias"][0]
    return jax.nn.log_softmax(score, axis=-1), now


class Asker:
    """Writes the searches a person would type for an instruction, the five likeliest."""

    START, END = 0, 2

    def __init__(self, weights, words, longest=48):
        self.weights, self.longest = Weights(weights).read(), longest
        self.words = Tokenizer.from_file(str(words))

    def __call__(self, text, beams=5):
        text = text.lower().replace('"', "").replace("'", "").strip()
        ids = self.words.encode(text.split(", and price lower than")[0]).ids
        read = np.ones((1, -(-len(ids) // 32) * 32), np.int32)
        read[0, : len(ids)] = ids
        real = np.arange(read.shape[1]) < len(ids)
        memory = bart_read(self.weights, read, real)
        blank = jnp.zeros((beams, self.longest, 768))
        _, past = bart_next(
            self.weights, np.full(beams, self.END), 0, [(blank, blank)] * 6, memory, real
        )
        total, kept, done = np.full(beams, -np.inf), [[self.END, self.START]] * beams, []
        total[0] = 0
        for size in range(2, self.longest):
            last = np.array([some[-1] for some in kept])
            likely, past = bart_next(self.weights, last, size - 1, past, memory, real)
            likely = np.array(likely, float) + total[:, None]
            for row, some in zip(likely, kept, strict=True):
                # No three words twice.
                for n in range(size - 2):
                    if some[n : n + 2] == some[-2:]:
                        row[some[n + 2]] = -np.inf
            best = np.argpartition(-likely, 2 * beams, axis=None)[: 2 * beams]
            best = best[np.argsort(-likely.ravel()[best])]
            going = []
            rows, new = np.unravel_index(best, likely.shape)
            for rank, (row, word) in enumerate(zip(rows, new, strict=True)):
                if word == self.END:
                    if rank < beams:
                        done.append((likely[row, word] / size, kept[row]))
                elif len(going) < beams:
                    going.append((row, int(word)))
            if len(done) >= beams:
                break
            rows, new = map(list, zip(*going, strict=True))
            total, kept = likely[rows, new], [[*kept[r], n] for r, n in going]
            past = [tuple(one[np.array(rows)] for one in pair) for pair in past]
        done = sorted(done, key=lambda one: -one[0])[:beams]
        return [self.words.decode(some, skip_special_tokens=True).strip() for _, some in done]


asker = Asker(asker_file, bart_words)
five = [asker(goal["text"]) for goal in goals]
pd.DataFrame({"instruction": [g["text"] for g in goals[:6]], "typed": [a[0] for a in five[:6]]})
```

**Output**

| instruction | typed |
| --- | --- |
| i need a long clip-in hair extension which is natural looking, and price lower than 30.00 dollars | long clip-in hair extension |
| i want a noise cancelling cosycost usb microphone, and price lower than 60.00 dollars | noise cancelling cosycost usb microphone |
| i'm looking for hair treatments that are sulfate and paraben free and are of high quality too. i need it in bottle for with 60 capsules, and price lower than 60.00 dollars | sulfate and paraben free hair treatments |
| i need gluten free vegetarian smoked peppered bacon - 4 ounce (pack of 2), and price lower than 50.00 dollars | gluten free vegetarian smoked peppered bacon - 4 ounce (pack of 2) |
| find me a high speed dual style package with  12" power amplifier car subwoofer, and price lower than 180.00 dollars | high speed dual style package with 12 power amplifier car subwoofer |
| i'm looking for a space-saving ottoman bench to match my blue living room. pick that one that's 100x45x45cm, and price lower than 430.00 dollars | living room ottoman bench 100x45x45cm |

## Search for everything that will be typed

<sub>**kind** python</sub>

```python
# @name Search for everything that will be typed
# @fetch qualities_file https://huggingface.co/datasets/YWZBrandon/webshop-data/resolve/ce990fff5aee388db2706f07820c578ab68e0453/items_ins_v2.json
# @timeout 3600
SHOPS = {"1,000": 1_000, "10,000": 10_000, "100,000": 100_000, "all": None}
instructions = [goal["text"].lower() for goal in goals]
typed = sorted(set(instructions) | {ask for some in five for ask in some})

search = Search(whole_shop(), typed)
wanted = np.isin(search.asins, [goal["asin"] for goal in goals])
found = {}
for shop, first in SHOPS.items():
    # The same instructions in a smaller shop: what they are after stays, other products go.
    inside = None if first is None else wanted | (np.arange(len(wanted)) < first)
    find = search.shop(inside)
    found[shop] = {query: find(query) for query in typed}

# The qualities the authors gave the products that some search finds. The score looks at them.
seen_places = {int(start) for shop in found.values() for some in shop.values() for start, _ in some}
numbers = np.searchsorted(search.where[:, 0], sorted(seen_places))
given = orjson.loads(qualities_file.read_bytes())
qualities = {
    asin: given.get(asin, {}).get("attributes") for asin in (search.asins[n] for n in numbers)
}
print(f"{len(qualities):,} products are found by some search")
pd.Series({shop: np.mean([len(f) for f in some.values()]) for shop, some in found.items()})
```

**Output**

| index | 0 |
| --- | --- |
| 1,000 | 49.65 |
| 10,000 | 49.9 |
| 100,000 | 49.95 |
| all | 49.97 |

```text title="stdout"
87,548 products are found by some search
```

## A visit

The shop has four kinds of page, and a shopper sees them as text: the search box, ten results at a
time, a product, and its description, features and reviews. The reviews are empty here, as they are
in the authors' own code.

## The shop's pages, as text

<sub>**kind** python</sub>

```python
# @name The shop's pages, as text
from functools import lru_cache


class Shelf:
    """Products by their place in the file."""

    def __init__(self, path, qualities):
        self.file, self.qualities = open(path, "rb"), qualities
        self.at = lru_cache(20_000)(self.read)

    def read(self, start, end):
        self.file.seek(start)
        raw = orjson.loads(self.file.read(end - start))
        prices = fee(raw)
        return {
            "asin": raw["asin"],
            "title": raw["name"],
            "about": raw["full_description"],
            "bullets": bullets_of(raw),
            "options": options_of(raw),
            "tag": " to ".join(f"${p}" for p in prices),
            "price": price(raw),
            "query": raw["query"].lower().strip(),
            "category": raw["product_category"],
            "attributes": self.qualities[raw["asin"]] or [],
        }


def button(text, pressed=False):
    return f"[clicked button] {text} [clicked button_]" if pressed else f"[button] {text} [button_]"


class Visit:
    """One trip to the shop, from the instruction to the purchase."""

    def __init__(self, goal, shelf, found, seed, offered=()):
        self.goal, self.shelf, self.found, self.offered = goal, shelf, found, offered
        self.chance = random.Random(seed)
        self.steps = self.searches = 0
        self.opened = set()
        self.bought = None
        self.enter()

    def enter(self):
        self.where, self.seen, self.item, self.picked = "door", set(), None, {}

    def search(self, query):
        self.steps, self.searches = self.steps + 1, self.searches + 1
        self.query, self.page = query, 1
        self.where = "results"

    def shown(self):
        places = self.found[self.query][10 * (self.page - 1) : 10 * self.page]
        return [self.shelf.at(*map(int, place)) for place in places]

    def read(self):
        """The page, and what can be done there."""
        lines = ["Instruction:", self.goal["text"], button("Back to Search")]
        buttons = ["back to search"]
        if self.where == "results":
            lines += [f"Page {self.page} (Total results: {len(self.found[self.query])})"]
            if self.page > 1:
                lines, buttons = [*lines, button("< Prev")], [*buttons, "< prev"]
            lines, buttons = [*lines, button("Next >")], [*buttons, "next >"]
            for item in self.shown():
                lines += [button(item["asin"], item["asin"] in self.seen)]
                lines += [item["title"], item["tag"]]
                buttons += [f"item - {item['title'].lower()}"]
        else:
            lines, buttons = [*lines, button("< Prev")], [*buttons, "< prev"]
        if self.where == "item":
            pressed = []
            for name, values in self.item["options"].items():
                lines += [name]
                for value in values:
                    clicked = value in self.picked.values()
                    lines += [button(value, clicked)]
                    pressed += [value] * clicked
            lines += [self.item["title"], f"Price: {self.item['tag']}", "Rating: N.A."]
            lines += [button(b) for b in ("Description", "Features", "Reviews", "Buy Now")]
            buttons += ["description", "features", "reviews", "buy now"]
            buttons += [v for values in self.item["options"].values() for v in values]
            lines = [f"You have clicked {value}." for value in reversed(pressed)] + lines
        elif self.where == "description":
            lines += [self.item["about"]]
        elif self.where == "features":
            lines += self.item["bullets"]
        actions = [f"click[{name}]" for name in dict.fromkeys(buttons)]
        return "\n".join(line for line in lines if line.strip()), self.few(actions)

    def few(self, actions):
        """The authors' cut for long pages: each time a 21st button comes, ten of the later ones
        stay, drawn at random."""
        kept = []
        for action in actions:
            kept.append(action)
            if len(kept) > 20:
                kept = kept[:6] + self.chance.sample(kept[6:], 10)
        return kept

    def do(self, action):
        self.press(action.removeprefix("click[")[:-1])

    def press(self, name):
        self.steps += 1
        if name == "back to search":
            self.enter()
        elif name == "next >":
            self.page += 1
        elif name == "< prev" and self.where == "results":
            self.page -= 1
        elif name == "< prev" and self.where == "item":
            self.where, self.item, self.picked = "results", None, {}
        elif name == "< prev":
            self.where = "item"
        elif self.where == "results":
            self.item = next(i for i in self.shown() if f"item - {i['title'].lower()}" == name)
            self.where, self.picked = "item", {}
            self.seen.add(self.item["asin"])
            self.opened.add(self.item["asin"])
        elif name == "buy now":
            self.bought = self.item
        elif name in ("description", "features", "reviews"):
            self.where = name
        else:
            group = [key for key, values in self.item["options"].items() if name in values][-1]
            self.picked = {**self.picked, group: name}


visit = Visit(goals[0], Shelf(whole_shop(), qualities), found["all"], 0)
visit.search(five[0][0])
print(visit.read()[0][:1200])
```

```text title="stdout"
Instruction:
i need a long clip-in hair extension which is natural looking, and price lower than 30.00 dollars
[button] Back to Search [button_]
Page 1 (Total results: 50)
[button] Next > [button_]
[button] B09C337K8S [button_]
Hair Clip Extensions for Women Natural Looking Hair Extensions Clip in Hairpieces Black Synthetic Hair Extensions
$29.99
[button] B093BKWHFK [button_]
MJMOJO Hair Extensions Clip in Human Hair Extensions 120g 7pcs Straight Natural Black Hair Clip in Remy Human Hair Extensions Double Weft (16 inches #NST)
$63.99
[button] B099K9Z9L2 [button_]
Clip in Hair Extensions 20" Double Weft 100% Remy Human Hair Grade 8A Quality Thick Long Soft Silky Straight 7pcs 16clips for Women 70grams Chocolate Brown/Light Blonde #4/27 Color
$43.99
[button] B08PF2DJ4T [button_]
22 Inch Colored Party Highlights Straight Hair Clip Extension / Colored Clip in Hair Extensions Rainbow Heat-Resistant Synthetic Straight - Cospaly Fashion Party Christmas Gift For Kids Girls (Blue (10 Pcs))
$12.88
[button] B08PDYYKSP [button_]
22 Inch Colored Party Highlights Straight Hair Clip Extension / Colored Clip in Hair Extensions Rainbow Heat-Resistant Synthetic Straight - Cospaly Fashion Party Chri
```

### The score

A purchase gets a point for each quality that was asked for (such as *gluten free*), one for each
choice (such as *orange*), and one for a price within the limit. The sum is divided by all the
points there were, and then multiplied by how well the kind of product fits, from 0 to 1. A trip is
a **success** when the score is full. It does not have to be the product that the worker saw.

## The authors' score for a purchase

<sub>**kind** python</sub>

```python
# @name The authors' score for a purchase
# @fetch english https://huggingface.co/spacy/en_core_web_sm/resolve/8fb6f8155286360bf5486fe399e2738d1df7ded2/en_core_web_sm-any-py3-none-any.whl
# @timeout 1800
from io import BytesIO
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import spacy
from rapidfuzz import fuzz
from rapidfuzz.utils import default_process

ENGLISH = english.read_bytes()
COLORS = """alabaster apricot aqua ash asphalt azure banana beige black blue blush bordeaux bronze
brown burgundy camel camo caramel champagne charcoal cheetah chestnut chocolate christmas coffee
cognac copper coral cranberry cream crystal dark denim eggplant elephant espresso fuchsia gold
granite grape graphite grass gray green grey heather indigo ivory ivy khaki lavender lemon leopard
light lilac lime magenta maroon mauve merlot midnight mint mocha multicolor mushroom mustard natural
navy nude olive orange peach pewter pink plum purple rainbow red rose royal rust sand sapphire
seashell silver skull slate steel stone stonewash sunflower tan taupe teal tiger turquoise violet
walnut wheat white wine yellow""".split()


def plain(option):
    """The first color a choice names, or the choice itself."""
    return next((color for color in COLORS if color in option), option)


def alike(one, other):
    """Do they share most of their words? Anything but letters and numbers is ignored."""
    return round(fuzz.token_set_ratio(one, other, processor=default_process)) > 85


class Scorer:
    def __init__(self):
        with TemporaryDirectory() as folder:
            ZipFile(BytesIO(ENGLISH)).extractall(folder)
            model = next(Path(folder).glob("*/*/config.cfg")).parent
            self.reader = spacy.load(model, exclude=["parser", "ner", "lemmatizer"])
        self.nouns = lru_cache(100_000)(self.find_nouns)

    def find_nouns(self, name):
        return {t.text.lower() for t in self.reader(name) if t.pos_ in ("NOUN", "PROPN")}

    def type(self, item, goal):
        """Is it the kind of thing that was asked for?"""
        wanted = self.nouns(goal["name"])
        shared = len(self.nouns(item["title"]) & wanted) / len(wanted) if wanted else 0.2
        parts = ({p.strip() for p in x["category"].split("›")} for x in (item, goal))
        same = item["query"] == goal["query"] or len(set.intersection(*parts)) >= 2
        if shared < 0.1:
            return 0.1 if shared else 0.0
        return 1.0 if same or shared > 0.2 else 0.5

    def attributes(self, item, goal):
        """How many of the wanted qualities does it have?"""
        text = [item["title"], " ".join(item["bullets"]), item["about"]]
        text = "\n".join(text).lower()
        return sum(
            any(alike(have, want) for have in item["attributes"]) or want in text
            for want in goal["attributes"]
        )

    def options(self, picked, goal):
        """How many of the wanted choices were made?"""
        picked = [plain(p) for p in picked]
        return sum(any(alike(p, plain(want)) for p in picked) for want in goal["options"])

    def __call__(self, item, picked, goal):
        """All of it, and its four parts."""
        kind, has = self.type(item, goal), self.attributes(item, goal)
        chose, cheap = self.options(picked, goal), item["price"] <= goal["most"]
        wanted, choices = len(goal["attributes"]), len(goal["options"])
        return {
            "score": kind * (has + chose + cheap) / (wanted + choices + 1),
            "attributes": has / wanted,
            "options": chose / choices if choices else np.nan,
            "type": kind,
            "price": float(cheap),
        }
```

## Two shoppers who learned nothing

The paper's **simple rule** types the whole instruction and buys the first result, without choosing
a color or a size.

The second is *not in the paper*. It is still **a few lines of code**, but it reads the choices. It
opens each of the first ten results and buys the one within the price whose title and choices hold
the most words of the instruction. In each group of choices it presses the one that the instruction
names best. It was written once, before it had bought anything, and what it does was not changed
after.

## Send the shoppers in

<sub>**kind** python</sub>

```python
# @name Send the shoppers in
# @timeout 1800
from concurrent.futures import ThreadPoolExecutor


def rule(visit, query):
    """Take the first thing the search finds, and choose nothing."""
    visit.search(query)
    if visit.shown():
        visit.do(visit.read()[1][2])
        visit.press("buy now")


def named(text, wish):
    """How much of `text` the instruction names, and how many words that is."""
    have = set(words(text))
    return (len(have & wish) / len(have), len(have & wish)) if have else (0.0, 0)


def keywords(visit, query):
    """No learning: opens each of the first ten results, and buys the one within the price whose
    title and choices hold the most words of the instruction. In each group of choices it presses
    the one that the instruction names best."""
    visit.search(query)
    most = re.search(r"price lower than ([\d.]+)", query)
    most = float(most[1]) if most else np.inf
    wish = set(words(query.split(", and price lower than")[0]))
    best = (False, -1), None
    for action in [a for a in visit.read()[1] if a.startswith("click[item - ")]:
        visit.do(action)
        item = visit.item
        text = " ".join([item["title"], *(v for some in item["options"].values() for v in some)])
        cheap = float(item["tag"].split()[0][1:]) <= most
        best = max(best, ((cheap, named(text, wish)[1]), action), key=lambda one: one[0])
        visit.press("< prev")
    if best[1] is None:
        return
    visit.do(best[1])
    for values in visit.item["options"].values():
        value = max(values, key=lambda v: named(v, wish), default="")
        if named(value, wish)[1]:
            visit.press(value)
    visit.press("buy now")


def trained(visit, n, chooser, limit=100):
    """The authors' shopper types any of the searches it may type. From then on it reads each page,
    and presses a button drawn by its chance."""
    while visit.bought is None and visit.steps < limit:
        if visit.where == "door":
            visit.search(visit.chance.choice(visit.offered))
        else:
            page, actions = visit.read()
            visit.do(visit.chance.choices(actions, chooser(page, actions))[0])


NO_PURCHASE = dict.fromkeys(["score", "attributes", "options", "type", "price"], 0.0)


def outcome(visit, scorer):
    got = scorer(visit.bought, visit.picked.values(), visit.goal) if visit.bought else NO_PURCHASE
    if not visit.goal["options"]:
        got = {**got, "options": np.nan}
    trip = {"pages": visit.steps, "items": len(visit.opened), "searches": visit.searches}
    return got | {"right": got["score"] == 1} | trip


def send(shopper, shop="all", offered=None, hands=2):
    """One shopper, once for each instruction. `offered` has the searches it may choose from. Each
    of the `hands` works through its own share of the trips, with its own shelf and scorer."""

    def share(first):
        shelf, scorer, trips = Shelf(whole_shop(), qualities), Scorer(), {}
        for n in range(first, len(goals), hands):
            visit = Visit(goals[n], shelf, found[shop], n, offered[n] if offered else ())
            shopper(visit, n)
            trips[n] = outcome(visit, scorer)
        return trips

    with ThreadPoolExecutor(hands) as pool:
        trips = {n: trip for some in pool.map(share, range(hands)) for n, trip in some.items()}
    return pd.DataFrame([trips[n] for n in range(len(goals))])


def summary(trips):
    """Averages over the instructions: scores and successes in percent, then counts."""
    parts = ["score", "right", "attributes", "options", "type", "price"]
    return pd.concat([100 * trips[parts].mean(), trips[["pages", "items", "searches"]].mean()])


by_rule = {shop: send(lambda visit, n: rule(visit, instructions[n]), shop) for shop in SHOPS}
by_words = {shop: send(lambda visit, n: keywords(visit, instructions[n]), shop) for shop in SHOPS}
pd.DataFrame({"rule": summary(by_rule["all"]), "words": summary(by_words["all"])}).T.round(1)
```

**Output**

| index | score | right | attributes | options | type | price | pages | items | searches |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rule | 46.5 | 9.6 | 66 | 0 | 82.2 | 86.4 | 3 | 1 | 1 |
| words | 72.8 | 47 | 76.9 | 61.9 | 89.4 | 99 | 23.9 | 10 | 1 |

```text title="stderr"
/home/user/papers/webshop/.venv/lib/python3.14/site-packages/spacy/util.py:971: UserWarning: [W095] Model 'en_core_web_sm' (3.7.1) was trained with spaCy v3.7.2 and may not be 100% compatible with the current version (3.8.21). If you see errors or degraded performance, download a newer compatible model or retrain your custom model with the current spaCy version. For more details and available updates, run: python -m spacy validate
  warnings.warn(warn_msg)
```

## The trained shoppers

The first learned from people's trips. The second is the same one after many more trips on its own,
paid by the score. Both run the way the authors' test script does it: a button is drawn by its
chance, up to 100 pages a trip.

Both were also trained with a picture of the product. Those pictures were not to be had here, so
they get a blank one, the same that the authors give for a page without a picture. In the paper a
version without pictures does equally well.

## The shopper that learned from people

<sub>**kind** python</sub>

```python
# @name The shopper that learned from people
# @fetch taught_file https://huggingface.co/webshop/il-choice-bert-image_1/resolve/7051b8bd6e7aca03dac467e2cef998f104034d83/pytorch_model.bin
# @fetch bert_words https://huggingface.co/google-bert/bert-base-uncased/resolve/86b5e0934494bd15c9632b12f734a8a67f723594/tokenizer.json
# @timeout 7200
from functools import partial

taught = send(partial(trained, chooser=Chooser(taught_file, bert_words)), offered=five)
summary(taught).round(1).to_frame("trained")
```

**Output**

| index | trained |
| --- | --- |
| score | 60.2 |
| right | 30 |
| attributes | 68.4 |
| options | 44.5 |
| type | 87.1 |
| price | 85.8 |
| pages | 9.2 |
| items | 1.7 |
| searches | 1.4 |

```text title="stderr"
/home/user/papers/webshop/.venv/lib/python3.14/site-packages/spacy/util.py:971: UserWarning: [W095] Model 'en_core_web_sm' (3.7.1) was trained with spaCy v3.7.2 and may not be 100% compatible with the current version (3.8.21). If you see errors or degraded performance, download a newer compatible model or retrain your custom model with the current spaCy version. For more details and available updates, run: python -m spacy validate
  warnings.warn(warn_msg)
```

## The same, typing the instruction as it is

<sub>**kind** python</sub>

```python
# @name The same, typing the instruction as it is
# @fetch taught_file https://huggingface.co/webshop/il-choice-bert-image_1/resolve/7051b8bd6e7aca03dac467e2cef998f104034d83/pytorch_model.bin
# @fetch bert_words https://huggingface.co/google-bert/bert-base-uncased/resolve/86b5e0934494bd15c9632b12f734a8a67f723594/tokenizer.json
# @timeout 7200
from functools import partial

alone = [[text] for text in instructions]
plainly = send(partial(trained, chooser=Chooser(taught_file, bert_words)), offered=alone)
summary(plainly).round(1).to_frame("trained, types the instruction")
```

**Output**

| index | trained, types the instruction |
| --- | --- |
| score | 57.4 |
| right | 27.4 |
| attributes | 67.3 |
| options | 42.7 |
| type | 82.6 |
| price | 83.8 |
| pages | 10.5 |
| items | 1.6 |
| searches | 1.5 |

```text title="stderr"
/home/user/papers/webshop/.venv/lib/python3.14/site-packages/spacy/util.py:971: UserWarning: [W095] Model 'en_core_web_sm' (3.7.1) was trained with spaCy v3.7.2 and may not be 100% compatible with the current version (3.8.21). If you see errors or degraded performance, download a newer compatible model or retrain your custom model with the current spaCy version. For more details and available updates, run: python -m spacy validate
  warnings.warn(warn_msg)
```

## The shopper that also learned from rewards

<sub>**kind** python</sub>

```python
# @name The shopper that also learned from rewards
# @fetch rewarded_file https://huggingface.co/webshop/il-rl-choice-bert-image_1/resolve/1a0f94f9ca9a153dc67b5ad617298fead3f60f67/pytorch_model.bin
# @fetch bert_words https://huggingface.co/google-bert/bert-base-uncased/resolve/86b5e0934494bd15c9632b12f734a8a67f723594/tokenizer.json
# @timeout 7200
from functools import partial

rewarded = send(partial(trained, chooser=Chooser(rewarded_file, bert_words)), offered=five)
summary(rewarded).round(1).to_frame("trained, then rewarded")
```

**Output**

| index | trained, then rewarded |
| --- | --- |
| score | 62.6 |
| right | 27.8 |
| attributes | 71.6 |
| options | 39.6 |
| type | 89 |
| price | 91.4 |
| pages | 5.6 |
| items | 1.3 |
| searches | 1.6 |

```text title="stderr"
/home/user/papers/webshop/.venv/lib/python3.14/site-packages/spacy/util.py:971: UserWarning: [W095] Model 'en_core_web_sm' (3.7.1) was trained with spaCy v3.7.2 and may not be 100% compatible with the current version (3.8.21). If you see errors or degraded performance, download a newer compatible model or retrain your custom model with the current spaCy version. For more details and available updates, run: python -m spacy validate
  warnings.warn(warn_msg)
```

## All the shoppers

<sub>**kind** python</sub>

```python
# @name All the shoppers
# Score and success in the paper: figure 4.
PAPER = {
    "simple rule": (45.6, 9.6),
    "trained, types the instruction": (56.0, 26.3),
    "trained": (59.9, 29.1),
    "trained, then rewarded": (62.4, 28.7),
}
shoppers = pd.DataFrame(
    {
        "simple rule": summary(by_rule["all"]),
        "trained, types the instruction": summary(plainly),
        "trained": summary(taught),
        "trained, then rewarded": summary(rewarded),
        "few lines of code": summary(by_words["all"]),
    }
).T
paper = pd.DataFrame(PAPER, index=["score, paper", "right, paper"]).T
pd.concat([paper, shoppers.round(1)], axis=1).loc[shoppers.index]
```

**Output**

| index | score, paper | right, paper | score | right | attributes | options | type | price | pages | items | searches |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| simple rule | 45.6 | 9.6 | 46.5 | 9.6 | 66 | 0 | 82.2 | 86.4 | 3 | 1 | 1 |
| trained, types the instruction | 56 | 26.3 | 57.4 | 27.4 | 67.3 | 42.7 | 82.6 | 83.8 | 10.5 | 1.6 | 1.5 |
| trained | 59.9 | 29.1 | 60.2 | 30 | 68.4 | 44.5 | 87.1 | 85.8 | 9.2 | 1.7 | 1.4 |
| trained, then rewarded | 62.4 | 28.7 | 62.6 | 27.8 | 71.6 | 39.6 | 89 | 91.4 | 5.6 | 1.3 | 1.6 |
| few lines of code |  |  | 72.8 | 47 | 76.9 | 61.9 | 89.4 | 99 | 23.9 | 10 | 1 |

## Who buys the right thing?

<sub>**kind** python</sub>

```python
# @name Who buys the right thing?
import matplotlib.pyplot as plt

plt.style.use("strata")


def draw_success(shoppers, paper):
    fig, ax = plt.subplots(figsize=(9, 4))
    rows = range(len(shoppers))[::-1]
    ax.barh(rows, shoppers["right"], height=0.55, color="C0", label="here")
    said = paper["right, paper"].reindex(shoppers.index)
    ax.scatter(said, rows, color="C1", s=60, zorder=3, label="the paper")
    for people, percent, side in (
        ("average person", 50, "right"),
        ("practised person", 59.6, "left"),
    ):
        ax.axvline(percent, color="0.6", lw=1)
        ax.text(percent, len(shoppers) - 0.45, people, fontsize=8, ha=side)
    ax.set_yticks(rows, shoppers.index)
    ax.set_xlabel("instructions for which exactly the right thing was bought, %")
    ax.set_xlim(0, 75)
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


draw_success(shoppers, paper)
```

![cell output](results/1.png)

## A shopper who never picks wrong

How much is lost in searching, and how much in choosing? The paper lets a perfect chooser loose on
the 50 results of each search. It knows the score, and always takes the product and the choices that
get the most.

## A shopper who never picks wrong

<sub>**kind** python</sub>

```python
# @name A shopper who never picks wrong
# @timeout 1800
def best_purchase(item, goal, scorer):
    """The score of an item with the best choices one could make on its page."""
    reached = {frozenset()}
    for values in item["options"].values():
        meets = {
            frozenset(n for n, want in enumerate(goal["options"]) if alike(value, plain(want)))
            for value in map(plain, values)
        }
        reached |= {one | other for one in reached for other in meets}
    met = max(map(len, reached))
    kind = scorer.type(item, goal)
    parts = scorer.attributes(item, goal) + met + (item["price"] <= goal["most"]) if kind else 0
    return kind * parts / (len(goal["attributes"]) + len(goal["options"]) + 1)


def perfect(queries, shop):
    """What a perfect shopper gets from the 50 products each search finds."""
    shelf, scorer = Shelf(whole_shop(), qualities), Scorer()
    best = [
        max((best_purchase(shelf.at(*map(int, p)), goal, scorer) for p in shop[query]), default=0.0)
        for goal, query in zip(goals, queries, strict=True)
    ]
    return {"score": 100 * np.mean(best), "right": 100 * np.mean(np.array(best) == 1)}


oracle = pd.DataFrame(
    {
        "the instruction": perfect(instructions, found["all"]),
        "the trained asker's best": perfect([some[0] for some in five], found["all"]),
    }
).T
oracle.round(1)
```

**Output**

| index | score | right |
| --- | --- | --- |
| the instruction | 94.4 | 84 |
| the trained asker's best | 94.5 | 84 |

```text title="stderr"
/home/user/papers/webshop/.venv/lib/python3.14/site-packages/spacy/util.py:971: UserWarning: [W095] Model 'en_core_web_sm' (3.7.1) was trained with spaCy v3.7.2 and may not be 100% compatible with the current version (3.8.21). If you see errors or degraded performance, download a newer compatible model or retrain your custom model with the current spaCy version. For more details and available updates, run: python -m spacy validate
  warnings.warn(warn_msg)
```

## A smaller shop

*(Not in the paper.)* The whole shop needs a large machine, so the authors also give out one with
1,000 products. Do scores from the two mean the same? Here the 500 instructions stay as they are.
The products that they were written for stay too, and most others go.

## The trained shopper in a smaller shop

<sub>**kind** python</sub>

```python
# @name The trained shopper in a smaller shop
# @fetch taught_file https://huggingface.co/webshop/il-choice-bert-image_1/resolve/7051b8bd6e7aca03dac467e2cef998f104034d83/pytorch_model.bin
# @fetch bert_words https://huggingface.co/google-bert/bert-base-uncased/resolve/86b5e0934494bd15c9632b12f734a8a67f723594/tokenizer.json
# @timeout 7200
from functools import partial

small = send(partial(trained, chooser=Chooser(taught_file, bert_words)), "1,000", five)
summary(small).round(1).to_frame("trained, 1,000 products")
```

**Output**

| index | trained, 1,000 products |
| --- | --- |
| score | 59.1 |
| right | 36.2 |
| attributes | 68.7 |
| options | 48.3 |
| type | 79.9 |
| price | 86 |
| pages | 9.8 |
| items | 1.6 |
| searches | 1.5 |

```text title="stderr"
/home/user/papers/webshop/.venv/lib/python3.14/site-packages/spacy/util.py:971: UserWarning: [W095] Model 'en_core_web_sm' (3.7.1) was trained with spaCy v3.7.2 and may not be 100% compatible with the current version (3.8.21). If you see errors or degraded performance, download a newer compatible model or retrain your custom model with the current spaCy version. For more details and available updates, run: python -m spacy validate
  warnings.warn(warn_msg)
```

## The same instructions, fewer products

<sub>**kind** python</sub>

```python
# @name The same instructions, fewer products
sizes = pd.DataFrame(
    {
        "simple rule": {shop: 100 * trips["right"].mean() for shop, trips in by_rule.items()},
        "trained": {"1,000": 100 * small["right"].mean(), "all": 100 * taught["right"].mean()},
        "few lines of code": {shop: 100 * t["right"].mean() for shop, t in by_words.items()},
    }
).loc[list(SHOPS)]
sizes.rename_axis("products").reset_index().round(1)
```

**Output**

| products | simple rule | trained | few lines of code |
| --- | --- | --- | --- |
| 1,000 | 13 | 36.2 | 70.4 |
| 10,000 | 12.8 |  | 65.4 |
| 100,000 | 10.2 |  | 56.6 |
| all | 9.6 | 30 | 47 |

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


low, plain_il, il, rl = (
    shoppers.loc[name]
    for name in (
        "simple rule",
        "trained, types the instruction",
        "trained",
        "trained, then rewarded",
    )
)
top = max(il["right"], rl["right"])
perfect_plain = oracle.loc["the instruction", "right"]
PARTS = ["attributes", "options", "type", "price"]


def pair(one, digits=1):
    return f"{one['score']:.{digits}f} and {one['right']:.{digits}f}%"


claims = pd.DataFrame(
    [
        (
            "The trained shopper beats a simple rule by far",
            f"score and success {pair(il)}, against {pair(low)}",
            word([il["score"] >= low["score"] + 10, il["right"] >= 2 * low["right"]]),
        ),
        (
            "Rewards afterwards raise its score a little, and not its success",
            f"{pair(rl)} after rewards, {pair(il)} before",
            word([rl["score"] > il["score"], abs(rl["right"] - il["right"]) <= 3]),
        ),
        (
            "Learning what to type helps, but less than choosing well",
            f"{pair(plain_il)} when it types the instruction as it is, {pair(il)} when it types "
            "what it learned to",
            word(
                0 < il[what] - plain_il[what] < (il[what] - low[what]) / 2
                for what in ("score", "right")
            ),
        ),
        (
            "After rewards it looks around less",
            f"{rl['pages']:.1f} pages and {rl['items']:.1f} products a trip, "
            f"against {il['pages']:.1f} and {il['items']:.1f}",
            word(rl[what] < il[what] for what in ("pages", "items")),
        ),
        (
            "The choices on a product's page, such as its color, go wrong most",
            "right choices: "
            + ", ".join(f"{one['options']:.0f}%" for one in (low, il, rl))
            + "; the next lowest part: "
            + ", ".join(f"{one[PARTS].drop('options').min():.0f}%" for one in (low, il, rl)),
            word(one[PARTS].idxmin() == "options" for one in (low, il, rl)),
        ),
        (
            "Choosing is what holds it back: with a perfect choice a plain search does well",
            f"{perfect_plain:.1f}% success, {perfect_plain - top:.0f} points above the "
            "best trained shopper",
            word([perfect_plain >= 70, perfect_plain - top >= 40]),
        ),
        (
            "It must know language beforehand, people are far better, and it also works on Amazon",
            "",
            "not tested",
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
```

**Output**

| the paper says | here | verdict |
| --- | --- | --- |
| The trained shopper beats a simple rule by far | score and success 60.2 and 30.0%, against 46.5 and 9.6% | holds |
| Rewards afterwards raise its score a little, and not its success | 62.6 and 27.8% after rewards, 60.2 and 30.0% before | holds |
| Learning what to type helps, but less than choosing well | 57.4 and 27.4% when it types the instruction as it is, 60.2 and 30.0% when it types what it learned to | holds |
| After rewards it looks around less | 5.6 pages and 1.3 products a trip, against 9.2 and 1.7 | holds |
| The choices on a product's page, such as its color, go wrong most | right choices: 0%, 44%, 40%; the next lowest part: 66%, 68%, 72% | holds |
| Choosing is what holds it back: with a perfect choice a plain search does well | 84.0% success, 54 points above the best trained shopper | holds |
| It must know language beforehand, people are far better, and it also works on Amazon |  | not tested |

## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. No mark was changed.
What differs from the paper, and what was settled later:

- **The search engine** is written again in NumPy, with Lucene's rules and the authors' settings.
- **The limits on the price** are drawn by chance in the authors' code, and their draw was not kept.
- **The trained shoppers** are the authors' weights, written out in JAX. They learned with pictures
  of the products and get a blank one here. Short trials came first, to settle how to run them. On
  all 500 instructions, a version that never saw pictures bought the right thing in 21.6% of trips,
  where the paper has 28.4. Another way to run the rewarded one gave 28.0%, but 61 of its trips
  never ended. Both now run as the authors' own test script does it.
- **The few lines of code** were not part of the first list. They were added before any score was
  seen, written once, and not changed.
- **What needs people, or more training,** is not tested: how well people do, a shopper that knows
  no language beforehand, and shopping on Amazon and eBay.

A cell that says *not tested* is one that this notebook cannot answer.

## The main claims, tested

<sub>**kind** python</sub>

```python
# @name The main claims, tested
NOTHING = ("", "not tested")
WHERE = (
    "abstract; section 5.2; figure 4",
    "section 5.2; figure 4",
    "section 5.2; figure 4",
    "section 5.3; table 2",
    "section 5.3; table 2",
    "section 5.3; table 4",
    "abstract; sections 5.2 and 5.4",
)
few_words = shoppers.loc["few lines of code"]
best = il if il["right"] > rl["right"] else rl
BEYOND = {
    0: (
        f"against a rule of a few lines that also reads the choices: {pair(best)}, against "
        f"{pair(few_words)}",
        word([best["score"] > few_words["score"], best["right"] > few_words["right"]]),
    )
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
| The trained shopper beats a simple rule by far | abstract; section 5.2; figure 4 | score and success 60.2 and 30.0%, against 46.5 and 9.6% | holds | against a rule of a few lines that also reads the choices: 60.2 and 30.0%, against 72.8 and 47.0% | does not hold |
| Rewards afterwards raise its score a little, and not its success | section 5.2; figure 4 | 62.6 and 27.8% after rewards, 60.2 and 30.0% before | holds |  | not tested |
| Learning what to type helps, but less than choosing well | section 5.2; figure 4 | 57.4 and 27.4% when it types the instruction as it is, 60.2 and 30.0% when it types what it learned to | holds |  | not tested |
| After rewards it looks around less | section 5.3; table 2 | 5.6 pages and 1.3 products a trip, against 9.2 and 1.7 | holds |  | not tested |
| The choices on a product's page, such as its color, go wrong most | section 5.3; table 2 | right choices: 0%, 44%, 40%; the next lowest part: 66%, 68%, 72% | holds |  | not tested |
| Choosing is what holds it back: with a perfect choice a plain search does well | section 5.3; table 4 | 84.0% success, 54 points above the best trained shopper | holds |  | not tested |
| It must know language beforehand, people are far better, and it also works on Amazon | abstract; sections 5.2 and 5.4 |  | not tested |  | not tested |

## Use it

- **Your own shopper.** Write a function that takes a visit and the number of its instruction. It
  reads with `visit.read`, clicks with `visit.do`, and the trip counts once it buys. Hand it to
  `send`, and `summary` gives its scores. `keywords` is one to start from.
- **Compare on the same shop.** Say how many products it has. A score from the shop with 1,000 is
  not one from the shop with all of them.
- **The original** is at [princeton-nlp/WebShop](https://github.com/princeton-nlp/WebShop), with a
  website that people can shop in too.
- **Cite the paper** for the task, the instructions and the trained models: Yao, Chen, Yang and
  Narasimhan, *WebShop: Towards Scalable Real-World Web Interaction with Grounded Language Agents*,
  NeurIPS 2022. Cite this notebook for the check.

*Data: products, instructions and trained models by the authors of WebShop, the products from a copy
on Hugging Face.*
