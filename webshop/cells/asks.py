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
