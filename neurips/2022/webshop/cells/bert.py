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
