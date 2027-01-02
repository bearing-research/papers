# Sanity Checks for Saliency Maps, rebuilt

*Sanity Checks for Saliency Maps* (Adebayo, Gilmer, Muelly, Goodfellow, Hardt and Kim, NeurIPS 2018,
[arXiv:1810.03292](https://arxiv.org/abs/1810.03292)).

A saliency map is a picture of where a network looked when it gave an answer. Many of them look
convincing. The paper asks a question so simple that nobody had asked it: does the map change when
the network knows nothing? Fill the layers with chance numbers, or teach the network nonsense, and a
map that stays the same cannot be a picture of what the network knows.

Here seven kinds of map are put to both tests, on the network the paper used for photos and on two
small ones, and then asked one thing more: do the maps that fail really miss what matters?

## A network for photos

## A network taught on a million photos

<sub>**kind** python</sub>

```python
# @name A network taught on a million photos
# @fetch inception_file https://huggingface.co/timm/inception_v3.tf_in1k/resolve/66b661ec41ecca792eb6ae2d36855c9c08f703e0/model.safetensors
# @fetch names_file https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/0f6e9efda54a9d35ab6de6b6dda1581aad18b3d6/imagenet-simple-labels.json
# Inception v3 with the weights Google published, the network the paper looks into, written out in
# JAX. Each convolution is followed by a layer that shifts and scales; both are folded into one.
import json
import struct

import jax
import jax.numpy as jnp
import numpy as np


def stored_in(path):
    """The arrays in a file of weights: a list of names and places, and then the numbers."""
    raw = open(path, "rb").read()
    length = struct.unpack("<Q", raw[:8])[0]
    return {
        name: np.frombuffer(
            raw, "<f4", int(np.prod(at["shape"])), 8 + length + at["data_offsets"][0]
        ).reshape(at["shape"])
        for name, at in json.loads(raw[8 : 8 + length]).items()
        if name != "__metadata__" and at["dtype"] == "F32"
    }


def folded(stored):
    """One filter and one shift for each convolution, and the last layer's."""
    weights = {}
    for name in stored:
        if name.endswith(".conv.weight"):
            layer = name.removesuffix(".conv.weight")
            scale = stored[f"{layer}.bn.weight"] / np.sqrt(stored[f"{layer}.bn.running_var"] + 1e-3)
            shift = stored[f"{layer}.bn.bias"] - scale * stored[f"{layer}.bn.running_mean"]
            filters = stored[name] * scale[:, None, None, None]
            weights[layer] = (jnp.asarray(filters.transpose(2, 3, 1, 0)), jnp.asarray(shift))
    weights["fc"] = (jnp.asarray(stored["fc.weight"].T), jnp.asarray(stored["fc.bias"]))
    return weights


# The way through each block: branches side by side, each a list of (layer, step) pairs. "mean" and
# "max" pool over 3 by 3 places; a list inside a branch is two layers fed the same thing. A filter
# looks past the edge unless its step is 2.
BLOCK_5 = (
    ["branch1x1"],
    ["branch5x5_1", "branch5x5_2"],
    ["branch3x3dbl_1", "branch3x3dbl_2", "branch3x3dbl_3"],
    ["mean", "branch_pool"],
)
BLOCK_6 = (
    ["branch1x1"],
    ["branch7x7_1", "branch7x7_2", "branch7x7_3"],
    ["branch7x7dbl_1", "branch7x7dbl_2", "branch7x7dbl_3", "branch7x7dbl_4", "branch7x7dbl_5"],
    ["mean", "branch_pool"],
)
BLOCK_7 = (
    ["branch1x1"],
    ["branch3x3_1", ("branch3x3_2a", "branch3x3_2b")],
    ["branch3x3dbl_1", "branch3x3dbl_2", ("branch3x3dbl_3a", "branch3x3dbl_3b")],
    ["mean", "branch_pool"],
)
BLOCKS = {
    "Mixed_5b": BLOCK_5,
    "Mixed_5c": BLOCK_5,
    "Mixed_5d": BLOCK_5,
    "Mixed_6a": (
        ["branch3x3 /2"],
        ["branch3x3dbl_1", "branch3x3dbl_2", "branch3x3dbl_3 /2"],
        ["max /2"],
    ),
    "Mixed_6b": BLOCK_6,
    "Mixed_6c": BLOCK_6,
    "Mixed_6d": BLOCK_6,
    "Mixed_6e": BLOCK_6,
    "Mixed_7a": (
        ["branch3x3_1", "branch3x3_2 /2"],
        ["branch7x7x3_1", "branch7x7x3_2", "branch7x7x3_3", "branch7x7x3_4 /2"],
        ["max /2"],
    ),
    "Mixed_7b": BLOCK_7,
    "Mixed_7c": BLOCK_7,
}


def bend(x, guided):
    """Nothing below 0. Guided, a slope on its way back is cut at 0 too."""

    @jax.custom_vjp
    def cut(x):
        return jax.nn.relu(x)

    cut.defvjp(lambda x: (jax.nn.relu(x), x > 0), lambda on, g: (jax.nn.relu(g) * on,))
    return cut(x) if guided else jax.nn.relu(x)


def pooled(x, how, step):
    edge = "VALID" if step == 2 else "SAME"
    size, steps = (1, 3, 3, 1), (1, step, step, 1)
    if how == "max":
        return jax.lax.reduce_window(x, -jnp.inf, jax.lax.max, size, steps, edge)
    total = jax.lax.reduce_window(x, 0.0, jax.lax.add, size, steps, edge)
    return total / jax.lax.reduce_window(
        jnp.ones((1, *x.shape[1:3], 1)), 0.0, jax.lax.add, size, steps, edge
    )


def convolved(layer, x, guided, step=1, edge="SAME"):
    filters, shift = layer
    out = jax.lax.conv_general_dilated(
        x, filters, (step, step), edge, dimension_numbers=("NHWC", "HWIO", "NHWC")
    )
    return bend(out + shift, guided)


def body(weights, x, guided=False):
    """All but the last layer: 2,048 maps of 8 by 8 places for photos of 299 by 299."""
    x = convolved(weights["Conv2d_1a_3x3"], x, guided, 2, "VALID")
    x = convolved(weights["Conv2d_2a_3x3"], x, guided, 1, "VALID")
    x = pooled(convolved(weights["Conv2d_2b_3x3"], x, guided), "max", 2)
    x = convolved(weights["Conv2d_3b_1x1"], x, guided)
    x = pooled(convolved(weights["Conv2d_4a_3x3"], x, guided, 1, "VALID"), "max", 2)
    for block, branches in BLOCKS.items():
        ends = []
        for branch in branches:
            out = x
            for stop in branch:
                if isinstance(stop, tuple):
                    sides = [convolved(weights[f"{block}.{s}"], out, guided) for s in stop]
                    out = jnp.concatenate(sides, -1)
                    continue
                name, _, halved = stop.partition(" /")
                step = 2 if halved else 1
                if name in ("mean", "max"):
                    out = pooled(out, name, step)
                else:
                    edge = "VALID" if halved else "SAME"
                    out = convolved(weights[f"{block}.{name}"], out, guided, step, edge)
            ends.append(out)
        x = jnp.concatenate(ends, -1)
    return x


def top(weights, maps):
    matrix, shift = weights["fc"]
    return maps.mean((1, 2)) @ matrix + shift


taught = folded(stored_in(inception_file))
label_names = json.load(open(names_file))
f"{sum(a.size + b.size for a, b in taught.values()):,} numbers in {len(taught)} layers"
```

```json title="Output"
"23,817,352 numbers in 95 layers"
```

## Photos it has never seen

<sub>**kind** python</sub>

```python
# @name Photos it has never seen
# @fetch photos_file https://huggingface.co/datasets/danjacobellis/kodak/resolve/8ad2123f7cc141390636df3632dda7c77a7914b1/data/validation-00000-of-00001.parquet
# The Kodak set, 24 photos often used to compare ways of storing pictures. They have no labels, so
# each map is asked about the network's own first guess. The ten it is surest about are kept.
import io

import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

KEPT, SHOWN = 10, 8  # how many photos, and which of them is drawn


def squared(stored):
    """The middle square of a photo, 299 points a side, from -1 to 1."""
    photo = Image.open(io.BytesIO(stored)).convert("RGB")
    side = min(photo.size)
    left, upper = (photo.width - side) // 2, (photo.height - side) // 2
    photo = photo.crop((left, upper, left + side, upper + side))
    return np.asarray(photo.resize((299, 299), Image.Resampling.BICUBIC), np.float32) / 127.5 - 1


everything = np.stack(
    [squared(row["bytes"]) for row in pq.read_table(photos_file)["image"].to_pylist()]
)
shares = np.concatenate(
    [
        np.asarray(
            jax.nn.softmax(jax.jit(lambda x: top(taught, body(taught, x)))(everything[n : n + 8]))
        )
        for n in range(0, len(everything), 8)
    ]
)
surest = np.sort(np.argsort(-shares.max(1))[:KEPT])
photos, guesses = everything[surest], shares[surest].argmax(1)
pd.DataFrame(
    {
        "photo": surest + 1,
        "first guess": [label_names[g] for g in guesses],
        "share": shares[surest].max(1),
    }
)
```

**Output**

| photo | first guess | share |
| --- | --- | --- |
| 4 | cowboy hat | 0.8927 |
| 6 | trimaran | 0.7567 |
| 9 | catamaran | 0.7481 |
| 10 | trimaran | 0.8018 |
| 12 | swimsuit | 0.8119 |
| 13 | valley | 0.9834 |
| 14 | paddle | 0.924 |
| 20 | military aircraft | 0.7398 |
| 21 | lighthouse | 0.9814 |
| 23 | macaw | 0.9644 |

## Seven maps

- The **slope** says how much the answer would rise if a point were a little brighter.
- The **smoothed slope** is the mean of that over pictures with noise on them (SmoothGrad).
- **Picture times slope**, and **integrated gradients**, which adds up slopes on the way from black
  to the picture, both end with a multiplication by the picture.
- **Guided backpropagation** cuts off what is negative at each layer on the way back.
- **GradCAM** looks at the last maps before the answer, 8 by 8 places, and stretches them.
- **Guided GradCAM** is the last two multiplied.

## Seven ways to ask where a network looked

<sub>**kind** python</sub>

```python
# @name Seven ways to ask where a network looked
# Each gives one number for each color of each point, or for GradCAM for each point. `score` takes
# pictures and gives one number for each, `black` is a picture of nothing.
NOISE, LOOKS = 0.15, 12


def slope_of(score, x):
    return jax.grad(lambda x: score(x).sum())(x)


def mean_slope(score, pictures):
    """The mean slope over several lots of the same pictures, all in one go."""
    lots, count = pictures.shape[:2]
    slopes = slope_of(
        lambda x: score(x).reshape(lots, count), pictures.reshape(-1, *pictures.shape[2:])
    )
    return slopes.reshape(pictures.shape).mean(0)


def smoothed(score, x, key):
    """The mean slope at pictures with noise on them, the noise 0.15 times their range."""
    spread = NOISE * (x.max((1, 2, 3), keepdims=True) - x.min((1, 2, 3), keepdims=True))
    return mean_slope(score, x + spread * jax.random.normal(key, (LOOKS, *x.shape)))


def along_the_way(score, x, black):
    """Integrated gradients: the mean slope on the way from black to the picture, times the
    picture less black."""
    steps = (jnp.arange(LOOKS) + 0.5) / LOOKS
    way = black + steps[:, None, None, None, None] * (x - black)
    return mean_slope(score, way) * (x - black)


def grad_cam(last_maps, rest, side):
    """How much each place of the last maps speaks for the answer: the maps added up, each times
    its mean slope, what is below 0 cut, and stretched to the size of the picture."""
    slopes = slope_of(rest, last_maps)
    marks = jax.nn.relu((last_maps * slopes.mean((1, 2), keepdims=True)).sum(3))
    return jax.image.resize(marks, (len(marks), side, side), "linear")[..., None]


def all_maps(lower, rest, x, black, key):
    """`lower(x, guided)` gives the last maps, `rest(maps)` the score of the answer asked about."""

    def score(x):
        return rest(lower(x, False))

    slope = slope_of(score, x)
    guided = slope_of(lambda x: rest(lower(x, True)), x)
    marks = grad_cam(lower(x, False), rest, x.shape[1])
    return {
        "slope": slope,
        "smoothed slope": smoothed(score, x, key),
        "picture times slope": x * slope,
        "integrated gradients": along_the_way(score, x, black),
        "guided backpropagation": guided,
        "GradCAM": marks,
        "guided GradCAM": guided * marks,
    }


def ranks(values):
    """Places in order, ties sharing their mean place."""
    _, where, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[where.ravel()]


def alike(one, other, signed):
    """Rank correlation of two maps, one number a point: the colors added up, with their signs or
    without. Nothing if one of them is blank, which GradCAM's can be."""
    one, other = (
        np.asarray(m if signed else np.abs(m), float).sum(-1).ravel() for m in (one, other)
    )
    if one.std() == 0 or other.std() == 0:
        return np.nan
    return float(np.corrcoef(ranks(one), ranks(other))[0, 1])
```

## First test: wipe what it knows

The layers are filled with chance numbers from the top down, and after each step the maps are drawn
again. Two maps are compared by rank correlation: 1 for the same order of points, 0 for nothing in
common. Maps can be compared with their signs, or only by how strongly they mark.

## Wipe the network from the top down

<sub>**kind** python</sub>

```python
# @name Wipe the network from the top down
# @timeout 7200
# The layers are filled with chance numbers from the last one down, as wide as those they replace
# (none beyond twice the width, as in the paper), and each map is asked about the same answer.
STAGES = {
    "nothing": (),
    "last layer": ("fc",),
    "and the last block": ("Mixed_7c",),
    "and the two before it": ("Mixed_7b", "Mixed_7a"),
    "and the five before those": ("Mixed_6e", "Mixed_6d", "Mixed_6c", "Mixed_6b", "Mixed_6a"),
    "everything": ("Mixed_5", "Conv2d"),
}


def wiped(weights, starts, seed):
    """The same network with the layers whose names start like one of `starts` redrawn."""
    out = dict(weights)
    for number, layer in enumerate(sorted(weights)):
        if layer.startswith(tuple(starts)):
            filters, shift = weights[layer]
            key = jax.random.fold_in(jax.random.key(seed), number)
            drawn = jax.random.truncated_normal(key, -2, 2, filters.shape)
            out[layer] = (filters.std() * drawn / 0.88, jnp.zeros_like(shift))
    return out


@jax.jit
def maps_of_photo(weights, photo, asked):
    return all_maps(
        lambda x, guided: body(weights, x, guided),
        lambda maps: top(weights, maps)[:, asked],
        photo[None],
        -jnp.ones_like(photo)[None],
        jax.random.key(0),
    )


def sobel(photo):
    """How sharply the brightness changes at each point, by the usual 3 by 3 filters."""
    gray = np.pad(photo.mean(2), 1, mode="edge")
    down = gray[2:] - gray[:-2]
    across = gray[:, 2:] - gray[:, :-2]
    down = down[:, :-2] + 2 * down[:, 1:-1] + down[:, 2:]
    across = across[:-2] + 2 * across[1:-1] + across[2:]
    return np.hypot(down, across)[..., None]


rows, shown_maps, photo_maps = [], {}, {}
for stage in STAGES:
    so_far = [name for s in list(STAGES)[: list(STAGES).index(stage) + 1] for name in STAGES[s]]
    weights = wiped(taught, so_far, 1) if so_far else taught
    for number, (photo, asked) in enumerate(zip(photos, guesses, strict=True)):
        found = {k: np.asarray(v[0]) for k, v in maps_of_photo(weights, photo, int(asked)).items()}
        if stage == "nothing":
            photo_maps[number] = found
        for how, marks in found.items():
            first = photo_maps[number][how]
            rows.append(
                {
                    "wiped": stage,
                    "map": how,
                    "photo": int(surest[number]) + 1,
                    "with signs": alike(first, marks, True),
                    "without": alike(first, marks, False),
                    "like edges": alike(marks, sobel(photo), False),
                }
            )
            if number == SHOWN:
                shown_maps[stage, how] = np.abs(marks).sum(-1)
wiped_runs = pd.DataFrame(rows)
print(
    f"{wiped_runs['without'].isna().sum()} of {len(wiped_runs)} maps could not be compared, being blank"
)
wiped_means = wiped_runs.groupby(["wiped", "map"], sort=False)[["with signs", "without"]].mean()
wiped_means.unstack("wiped")
```

**Output**

| map | ('with signs', 'nothing') | ('with signs', 'last layer') | ('with signs', 'and the last block') | ('with signs', 'and the two before it') | ('with signs', 'and the five before those') | ('with signs', 'everything') | ('without', 'nothing') | ('without', 'last layer') | ('without', 'and the last block') | ('without', 'and the two before it') | ('without', 'and the five before those') | ('without', 'everything') |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GradCAM | 1 | 0.2858 | -0.1265 | -0.2243 | -0.07486 | 0.07141 | 1 | 0.2858 | -0.1265 | -0.2243 | -0.07486 | 0.07141 |
| guided GradCAM | 1 | 0.755 | 0.6871 | 0.625 | 0.6667 | 0.1572 | 1 | 0.3482 | 0.1198 | -0.01571 | 0.1422 | 0.1727 |
| guided backpropagation | 1 | 0.9971 | 0.9949 | 0.9938 | 0.9511 | 0.2303 | 1 | 0.9835 | 0.9712 | 0.9657 | 0.7642 | 0.1158 |
| integrated gradients | 1 | 0.1009 | 0.004618 | -0.0003103 | 0.01014 | -0.0006123 | 1 | 0.4936 | 0.401 | 0.3721 | 0.3733 | 0.3682 |
| picture times slope | 1 | 0.1399 | 0.009678 | 0.02193 | 0.001556 | 0.0005339 | 1 | 0.6228 | 0.5508 | 0.5653 | 0.5455 | 0.4492 |
| slope | 1 | 0.1374 | 0.006712 | 0.01544 | -0.001185 | 0.0009861 | 1 | 0.4213 | 0.3208 | 0.334 | 0.3282 | 0.1832 |
| smoothed slope | 1 | 0.08709 | -0.001311 | 0.008817 | 0.005861 | -0.002234 | 1 | 0.4232 | 0.2709 | 0.2501 | 0.2003 | 0.2795 |

```text title="stdout"
10 of 420 maps could not be compared, being blank
```

## A lighthouse, or what is left of it

<sub>**kind** python</sub>

```python
# @name A lighthouse, or what is left of it
import matplotlib.pyplot as plt

DRAWN = ("slope", "integrated gradients", "guided backpropagation", "GradCAM", "guided GradCAM")
DRAWN_STAGES = ("nothing", "last layer", "and the two before it", "everything")


def draw_wiped():
    plt.style.use("strata")
    fig, axes = plt.subplots(len(DRAWN), 5, figsize=(8, 8.3), layout="constrained")
    for line, how in zip(axes, DRAWN, strict=True):
        line[0].axis("off")
        line[0].text(0.5, 0.5, how.replace(" ", "\n"), ha="center", va="center", fontsize=10)
        for axis, stage in zip(line[1:], DRAWN_STAGES, strict=True):
            marks = shown_maps[stage, how]
            axis.imshow(np.clip(marks / np.quantile(marks, 0.99), 0, 1), cmap="gray")
            if how == DRAWN[0]:
                axis.set_title(f"wiped: {stage}", fontsize=8)
            axis.set(xticks=[], yticks=[])
    return fig


draw_wiped()
```

![cell output](results/1.png)

## How much of each map is left

<sub>**kind** python</sub>

```python
# @name How much of each map is left
MAP_COLORS = dict(
    zip(
        photo_maps[0],
        ("#0f766e", "#65a30d", "#a16207", "#ea580c", "#3b82f6", "#6d28d9", "#db2777"),
        strict=True,
    )
)


def draw_alike():
    plt.style.use("strata")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained", sharey=True)
    for axis, signs in zip(axes, ("with signs", "without"), strict=True):
        for how, color in MAP_COLORS.items():
            left = [wiped_means.loc[(stage, how), signs] for stage in STAGES]
            axis.plot(range(len(STAGES)), left, "o-", color=color, label=how)
        axis.set_xticks(range(len(STAGES)), [s.replace(" before", "\nbefore") for s in STAGES])
        axis.tick_params(axis="x", labelsize=8)
        axis.set_title(f"Alike to the map before wiping, {signs.split()[0]} signs")
    axes[0].set_ylabel("rank correlation, ten photos")
    axes[1].legend(fontsize=8)
    return fig


draw_alike()
```

![cell output](results/2.png)

## Second test: teach it nonsense

If the labels are dealt out by chance, a big enough network still learns them by heart. Its answers
then have nothing to do with what the pictures show, and a good map should look different.

## Two small networks, taught on true labels and on nonsense

<sub>**kind** python</sub>

```python
# @name Two small networks, taught on true labels and on nonsense
# @fetch digits_train https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz
# @fetch digits_train_labels https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz
# @fetch digits_test https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz
# @fetch digits_test_labels https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz
# @fetch clothes_train https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/train-images-idx3-ubyte.gz
# @fetch clothes_train_labels https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/train-labels-idx1-ubyte.gz
# @fetch clothes_test https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/t10k-images-idx3-ubyte.gz
# @fetch clothes_test_labels https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/t10k-labels-idx1-ubyte.gz
# @timeout 7200
# The paper's two: for digits a plain one with layers of 2,500, 1,500 and 500, for clothes one with
# two convolutions (5 by 5, 32 and 64 filters) and a layer of 1,024. Each learns from the first
# 5,000 pictures, once with their labels and once with the same labels dealt out by chance, until
# it knows more than 97 of 100 of them by heart.
import gzip

TAUGHT_ON, BATCH = 5_000, 100


def read_idx(path):
    raw = gzip.decompress(open(path, "rb").read())
    sizes = [int.from_bytes(raw[4 + 4 * n : 8 + 4 * n], "big") for n in range(raw[3])]
    return np.frombuffer(raw, np.uint8, offset=4 + 4 * raw[3]).reshape(sizes)


files = {
    "digits": (digits_train, digits_train_labels, digits_test, digits_test_labels),
    "clothes": (clothes_train, clothes_train_labels, clothes_test, clothes_test_labels),
}
small_data = {}
for name, paths in files.items():
    x, y, x_test, y_test = map(read_idx, paths)
    small_data[name] = {
        "x": (x[:TAUGHT_ON, :, :, None] / 255).astype(np.float32),
        "y": y[:TAUGHT_ON].astype(np.int32),
        "x test": (x_test[..., None] / 255).astype(np.float32),
        "y test": y_test.astype(np.int32),
    }
SHAPES = {
    "digits": ((784, 2500), (2500, 1500), (1500, 500), (500, 10)),
    "clothes": ((25, 32), (25 * 32, 64), (7 * 7 * 64, 1024), (1024, 10)),
}


def fresh(name, seed):
    keys = jax.random.split(jax.random.key(seed), 4)
    return [
        (jax.random.normal(k, s) * (2 / s[0]) ** 0.5, jnp.zeros(s[1]))
        for k, s in zip(keys, SHAPES[name], strict=True)
    ]


def small_body(net, x, guided=False):
    """Up to the last convolution's maps, or for the plain network the picture itself. A
    convolution is written as one multiplication of each place's 5 by 5 neighbors."""
    if net[0][0].shape[0] == 784:
        return x
    for w, b in net[:2]:
        side = x.shape[1]
        x = jnp.pad(x, ((0, 0), (2, 2), (2, 2), (0, 0)))
        near = [x[:, i : i + side, j : j + side] for i in range(5) for j in range(5)]
        x = bend(jnp.concatenate(near, -1) @ w + b, guided)
        x = x.reshape(len(x), side // 2, 2, side // 2, 2, -1).max((2, 4))
    return x


def small_top(net, x, guided=False):
    layers = net if net[0][0].shape[0] == 784 else net[2:]
    x = x.reshape(len(x), -1)
    for w, b in layers[:-1]:
        x = bend(x @ w + b, guided)
    w, b = layers[-1]
    return x @ w + b


def small_scores(net, x):
    return small_top(net, small_body(net, x))


@jax.jit
def one_pass(net, memory, x, y, key):
    """All pictures once, in batches, by Adam with steps of 0.001. Also gives the share it got
    right on the way."""

    def loss(net, x, y):
        scores = small_scores(net, x)
        lost = -jnp.take_along_axis(jax.nn.log_softmax(scores), y[:, None], 1).mean()
        return lost, (scores.argmax(1) == y).mean()

    def step(held, rows):
        net, first, second, turn = held
        slopes, right_now = jax.grad(loss, has_aux=True)(net, x[rows], y[rows])
        turn = turn + 1
        first = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, first, slopes)
        second = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g * g, second, slopes)
        net = jax.tree.map(
            lambda w, m, v: (
                w - 1e-3 * (m / (1 - 0.9**turn)) / (jnp.sqrt(v / (1 - 0.999**turn)) + 1e-8)
            ),
            net,
            first,
            second,
        )
        return (net, first, second, turn), right_now

    order = jax.random.permutation(key, len(x)).reshape(-1, BATCH)
    (net, *memory), rights = jax.lax.scan(step, (net, *memory), order)
    return net, tuple(memory), rights.mean()


def right(net, x, y):
    parts = [small_scores(net, x[n : n + 1000]).argmax(1) for n in range(0, len(x), 1000)]
    return float((jnp.concatenate(parts) == y).mean())


def taught_small(name, labels, seed, most=100):
    net = fresh(name, seed)
    none = jax.tree.map(jnp.zeros_like, net)
    memory, x = (none, none, 0.0), jnp.asarray(small_data[name]["x"])
    for turn in range(most):
        order = jax.random.key(1000 * seed + turn)
        net, memory, knows = one_pass(net, memory, x, labels, order)
        if knows > 0.97:
            break
    return net, turn + 1


rows, small_nets = [], {}
for name, parts in small_data.items():
    # Each from a start of its own, so that no likeness is left over from a shared one.
    for seed, labels in enumerate(("true", "dealt out by chance")):
        told = parts["y"] if labels == "true" else np.random.default_rng(0).permutation(parts["y"])
        net, passes = taught_small(name, jnp.asarray(told), seed)
        small_nets[name, labels] = net
        rows.append(
            {
                "pictures": name,
                "labels": labels,
                "passes": passes,
                "right on those taught": right(net, parts["x"], told),
                "right on new ones": right(net, parts["x test"], parts["y test"]),
            }
        )
taught_runs = pd.DataFrame(rows)
taught_runs
```

**Output**

| pictures | labels | passes | right on those taught | right on new ones |
| --- | --- | --- | --- | --- |
| digits | true | 3 | 0.9944 | 0.9437 |
| digits | dealt out by chance | 23 | 0.982 | 0.0769 |
| clothes | true | 11 | 0.975 | 0.8683 |
| clothes | dealt out by chance | 22 | 0.9876 | 0.0883 |

## Maps of the small networks, before and after

<sub>**kind** python</sub>

```python
# @name Maps of the small networks, before and after
# @timeout 7200
# For 200 pictures it was not taught: each map of the network taught on true labels, next to the
# map after wiping layers from the last one down, and next to that of the network taught on nonsense.
PICTURES = 200


def small_wiped(net, count, seed):
    """The last `count` layers redrawn, each as wide as it was."""
    out = list(net)
    for n in range(len(net) - count, len(net)):
        w, b = net[n]
        drawn = jax.random.truncated_normal(jax.random.key(seed + n), -2, 2, w.shape)
        out[n] = (w.std() * drawn / 0.88, jnp.zeros_like(b))
    return out


@jax.jit
def maps_of_small(net, x, asked):
    """`asked` is the class of each picture."""

    def rest(net_maps, guided=False):
        each = jnp.tile(asked, len(net_maps) // len(asked))
        return jnp.take_along_axis(small_top(net, net_maps, guided), each[:, None], 1)[:, 0]

    found = all_maps(
        lambda x, guided: small_body(net, x, guided), rest, x, jnp.zeros_like(x), jax.random.key(0)
    )

    def both(x):
        return rest(small_body(net, x, True), True)

    found["guided backpropagation"] = slope_of(both, x)
    found["guided GradCAM"] = found["guided backpropagation"] * found["GradCAM"]
    if net[0][0].shape[0] == 784:
        del found["GradCAM"], found["guided GradCAM"]
    return found


rows, small_found = [], {}
for name, parts in small_data.items():
    x, asked = jnp.asarray(parts["x test"][:PICTURES]), jnp.asarray(parts["y test"][:PICTURES])
    net = small_nets[name, "true"]
    others = {f"last {n} layers wiped": small_wiped(net, n, 1) for n in range(1, 5)}
    others["taught on nonsense"] = small_nets[name, "dealt out by chance"]
    small_found[name, "true"] = first = {
        how: np.asarray(marks) for how, marks in maps_of_small(net, x, asked).items()
    }
    for case, other in others.items():
        then = {how: np.asarray(marks) for how, marks in maps_of_small(other, x, asked).items()}
        small_found[name, case] = then
        for how in first:
            pairs = list(zip(first[how], then[how], strict=True))
            rows.append(
                {
                    "pictures": name,
                    "case": case,
                    "map": how,
                    "with signs": np.nanmean([alike(a, b, True) for a, b in pairs]),
                    "blank": np.mean([not (a.any() and b.any()) for a, b in pairs]),
                    "without": np.nanmean([alike(a, b, False) for a, b in pairs]),
                }
            )
small_runs = pd.DataFrame(rows)
blank_small = small_runs.groupby("map")["blank"].max()
print(f"at most {blank_small.max():.0%} of the maps of one kind are blank ({blank_small.idxmax()})")
small_runs.drop(columns="blank").set_index(["pictures", "map", "case"]).unstack("case")
```

**Output**

| pictures | map | ('with signs', 'last 1 layers wiped') | ('with signs', 'last 2 layers wiped') | ('with signs', 'last 3 layers wiped') | ('with signs', 'last 4 layers wiped') | ('with signs', 'taught on nonsense') | ('without', 'last 1 layers wiped') | ('without', 'last 2 layers wiped') | ('without', 'last 3 layers wiped') | ('without', 'last 4 layers wiped') | ('without', 'taught on nonsense') |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clothes | GradCAM | 0.1106 | 0.03028 | 0.1205 | 0.1234 | 0.06106 | 0.1106 | 0.03028 | 0.1205 | 0.1234 | 0.06106 |
| clothes | guided GradCAM | 0.6043 | 0.5502 | 0.5114 | 0.3617 | 0.3723 | 0.3033 | 0.2159 | 0.2218 | 0.2029 | 0.1982 |
| clothes | guided backpropagation | 0.9223 | 0.8508 | 0.7582 | 0.6273 | 0.5491 | 0.838 | 0.7214 | 0.5412 | 0.4164 | 0.5016 |
| clothes | integrated gradients | -0.04008 | -0.002477 | 0.002052 | -0.01295 | -0.008155 | 0.8749 | 0.8735 | 0.8675 | 0.8664 | 0.875 |
| clothes | picture times slope | -0.0344 | -0.0004817 | 0.00284 | -0.01198 | -0.009738 | 0.8745 | 0.8724 | 0.8662 | 0.8661 | 0.8743 |
| clothes | slope | -0.03919 | -0.01163 | 0.001424 | -0.004229 | -0.005478 | 0.1697 | 0.1527 | 0.1316 | 0.1938 | 0.1749 |
| clothes | smoothed slope | -0.06233 | -0.02914 | -0.01914 | -0.004363 | 0.006351 | 0.1411 | 0.1175 | 0.06063 | 0.05163 | 0.09496 |
| digits | guided backpropagation | 0.9422 | 0.9268 | 0.7188 | 0.188 | 0.2982 | 0.844 | 0.8063 | 0.4537 | 0.07117 | 0.1617 |
| digits | integrated gradients | -0.006979 | 0.1062 | 0.002652 | -0.007901 | -0.009518 | 0.9932 | 0.9921 | 0.9915 | 0.9915 | 0.9915 |
| digits | picture times slope | 0.001476 | 0.1059 | 0.004221 | -0.006228 | -0.00898 | 0.9932 | 0.9921 | 0.9915 | 0.9915 | 0.9915 |
| digits | slope | -0.002675 | 0.09412 | -0.01025 | 0.003812 | -0.02271 | 0.1909 | 0.0932 | 0.006048 | 0.00636 | 0.05488 |
| digits | smoothed slope | -0.01755 | 0.09786 | -0.01618 | 0.004924 | -0.02106 | 0.2167 | 0.1164 | 0.003493 | 0.004913 | 0.06403 |

```text title="stdout"
at most 34% of the maps of one kind are blank (GradCAM)
```

## Why some maps look right anyway

## What a map shows with nothing learned at all

<sub>**kind** python</sub>

```python
# @name What a map shows with nothing learned at all
# Two of the paper's explanations. First: a picture times anything looks like the picture. Here
# clothes are multiplied with two lots of plain noise. Second: one convolution whose filters are
# drawn by chance already finds edges, since where a photo is flat its outputs are all on or all
# off together. The slope of the sum of its outputs is compared at the sharpest and the flattest
# tenth of the places: is it larger at an edge, and does it vary more around one?
# Black points stay black whatever they are multiplied with, so the first is also counted without.
clothes = small_data["clothes"]["x test"][:PICTURES]
rng = np.random.default_rng(0)
noise_alike = {
    signed: np.mean(
        [alike(x * rng.normal(size=x.shape), x * rng.normal(size=x.shape), signed) for x in clothes]
    )
    for signed in (True, False)
}
not_black = np.mean(
    [
        np.corrcoef(*(ranks(np.abs(x[x > 0] * rng.normal(size=(x > 0).sum()))) for _ in range(2)))[
            0, 1
        ]
        for x in clothes
    ]
)
print(
    f"clothes times noise, without signs: {noise_alike[False]:.2f}, only where not black {not_black:.2f}"
)


def one_layer_map(photo, seed, filters=64):
    """The slope of all outputs of one layer of chance 3 by 3 filters, added up."""
    drawn = jax.random.normal(jax.random.key(seed), (3, 3, 3, filters))
    return np.asarray(
        slope_of(
            lambda x: convolved((drawn, 0.0), x, False).sum((1, 2, 3)), jnp.asarray(photo[None])
        )
    )[0]


def edges_win(values, sharp, flat):
    """The share of pairs of an edge and a flat place in which the edge has the larger value."""
    order = ranks(values[sharp | flat])[sharp[sharp | flat]]
    return (order.sum() - len(order) * (len(order) + 1) / 2) / (sharp.sum() * flat.sum())


def unlike_around(marks):
    """How much a map varies within the 3 by 3 points around each."""
    flat = jnp.asarray(marks.sum(-1))[None, ..., None]
    return np.asarray(pooled(flat**2, "mean", 1) - pooled(flat, "mean", 1) ** 2)[0, ..., 0]


inner = slice(3, -3)
rows = []
for number, photo in enumerate(photos):
    edges = sobel(photo)[inner, inner, 0].ravel()
    sharp, flat = edges >= np.quantile(edges, 0.9), edges <= np.quantile(edges, 0.1)
    marks = one_layer_map(photo, number)
    rows.append(
        {
            "photo": int(surest[number]) + 1,
            "an edge is marked more": edges_win(
                np.abs(marks).sum(-1)[inner, inner].ravel(), sharp, flat
            ),
            "an edge is marked less evenly": edges_win(
                unlike_around(marks)[inner, inner].ravel(), sharp, flat
            ),
        }
    )
edge_runs = pd.DataFrame(rows)
edge_runs
```

**Output**

| photo | an edge is marked more | an edge is marked less evenly |
| --- | --- | --- |
| 4 | 0.4666 | 0.9715 |
| 6 | 0.576 | 0.9972 |
| 9 | 0.4408 | 0.9949 |
| 10 | 0.4776 | 0.9905 |
| 12 | 0.4597 | 0.9965 |
| 13 | 0.335 | 0.9906 |
| 14 | 0.3206 | 0.9876 |
| 20 | 0.4573 | 1 |
| 21 | 0.2504 | 0.9998 |
| 23 | 0.3104 | 0.9969 |

```text title="stdout"
clothes times noise, without signs: 0.87, only where not black 0.31
```

## Is a map that fails no use?

The paper does not say so, but it is how the test is often read. So here the maps have to show that
they find what matters to the network, by painting over what they mark.

## Does the map that fails find what matters?

<sub>**kind** python</sub>

```python
# @name Does the map that fails find what matters?
# @timeout 7200
# A map says which points matter for an answer. So cut the photo into 13 by 13 tiles, paint over the
# tenth of them that it marks most, each with its own mean color, and see how much less sure the
# network gets. Tiles drawn by chance, and those an edge filter likes best, which knows nothing of
# the network, are painted over as well.
TILE = 23


def tiles_of(values):
    """A page as (tiles down, points, tiles across, points, colors)."""
    return values.reshape(299 // TILE, TILE, 299 // TILE, TILE, -1)


def painted_over(photo, marks, share=0.1):
    strength = tiles_of(np.abs(marks).sum(-1)).sum((1, 3, 4))
    worst = np.argsort(-strength.ravel())[: round(share * strength.size)]
    gone = np.zeros(strength.size, bool)
    gone[worst] = True
    gone = gone.reshape(strength.shape)[:, None, :, None, None]
    tiles = tiles_of(photo)
    return np.where(gone, tiles.mean((1, 3), keepdims=True), tiles).reshape(photo.shape)


share_of = jax.jit(lambda x: jax.nn.softmax(top(taught, body(taught, x))))
rows = []
for number, (photo, asked) in enumerate(zip(photos, guesses, strict=True)):
    marks = {**photo_maps[number], "an edge filter": sobel(photo)}
    for seed in range(10):
        by_tile = np.random.default_rng(100 * number + seed).random((13, 13))
        marks[f"chance {seed}"] = by_tile.repeat(TILE, 0).repeat(TILE, 1)[..., None]
    pages = np.stack([photo, *(painted_over(photo, m) for m in marks.values())])
    before, *after = np.asarray(share_of(jnp.asarray(np.float32(pages))))[:, asked]
    rows += [
        (int(surest[number]) + 1, how.rstrip(" 0123456789"), before, left)
        for how, left in zip(marks, after, strict=True)
    ]
blank_runs = pd.DataFrame(rows, columns=["photo", "painted over by", "share before", "share after"])
blank_runs.groupby("painted over by", sort=False)[["share before", "share after"]].mean()
```

**Output**

| painted over by | share before | share after |
| --- | --- | --- |
| GradCAM | 0.8604 | 0.5505 |
| guided GradCAM | 0.8604 | 0.5059 |
| guided backpropagation | 0.8604 | 0.5929 |
| integrated gradients | 0.8604 | 0.6372 |
| picture times slope | 0.8604 | 0.7148 |
| slope | 0.8604 | 0.599 |
| smoothed slope | 0.8604 | 0.5977 |
| an edge filter | 0.8604 | 0.5624 |
| chance | 0.8604 | 0.744 |

## Next to the paper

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


UPPER, EVERY = "and the two before it", "last 4 layers wiped"
NONSENSE = "taught on nonsense"
SIGNS = ("with signs", "without")
big = wiped_runs.groupby(["wiped", "map"])[[*SIGNS, "like edges"]].mean()
small = small_runs.set_index(["pictures", "case", "map"])
SETS = ("digits", "clothes")


def of(pictures, case, how, signs):
    return small.loc[(pictures, case, how), signs]


GUIDED = ("guided backpropagation", "guided GradCAM")
TIMES_PICTURE = ("picture times slope", "integrated gradients")
memorized = taught_runs[taught_runs["labels"] != "true"].set_index("pictures")[
    "right on those taught"
]
edge_means = edge_runs.drop(columns="photo").mean()
at_first = big.loc["nothing", "like edges"]


def listed(hows, number):
    return ", ".join(f"{how} {number(how):.2f}" for how in hows)


claims = pd.DataFrame(
    [
        (
            "The slope and GradCAM change when the network's upper layers are wiped",
            "photos, last layer and three blocks wiped: slope "
            f"{big.loc[(UPPER, 'slope'), 'with signs']:.2f}, GradCAM "
            f"{big.loc[(UPPER, 'GradCAM'), 'with signs']:.2f}; small networks, all wiped: slope "
            + ", ".join(f"{of(s, EVERY, 'slope', 'with signs'):.2f} ({s})" for s in SETS),
            word(
                [
                    big.loc[(UPPER, "slope"), "with signs"] < 0.2,
                    big.loc[(UPPER, "GradCAM"), "with signs"] < 0.5,
                    *(of(s, EVERY, "slope", "with signs") < 0.2 for s in SETS),
                ]
            ),
        ),
        (
            "Guided backpropagation and guided GradCAM hardly notice",
            "how strongly they mark, photos, the same wiping: "
            + listed(GUIDED, lambda how: big.loc[(UPPER, how), "without"])
            + "; clothes, last layer wiped: "
            + listed(GUIDED, lambda how: of("clothes", "last 1 layers wiped", how, "without")),
            word(
                mark >= 0.7
                for how in GUIDED
                for mark in (
                    big.loc[(UPPER, how), "without"],
                    of("clothes", "last 1 layers wiped", how, "without"),
                )
            ),
        ),
        (
            "Maps that end with the picture as a factor keep its look while their signs go",
            "small networks, all wiped, without signs and with: "
            + "; ".join(
                f"{how}, {s} {of(s, EVERY, how, 'without'):.2f} and "
                f"{of(s, EVERY, how, 'with signs'):.2f}"
                for how in TIMES_PICTURE
                for s in SETS
            )
            + "; not counted, photos, last layer and three blocks wiped: "
            + listed(TIMES_PICTURE, lambda how: big.loc[(UPPER, how), "without"]),
            word(
                mark
                for how in TIMES_PICTURE
                for s in SETS
                for mark in (
                    of(s, EVERY, how, "without") >= 0.5,
                    of(s, EVERY, how, "with signs") < 0.2,
                )
            ),
        ),
        (
            "Taught on shuffled labels, the slope's map is another one",
            f"{memorized.min():.0%} or more of the nonsense learned; "
            + "; ".join(
                f"{how}: "
                + ", ".join(f"{of(s, NONSENSE, how, 'with signs'):.2f} ({s})" for s in SETS)
                for how in ("slope", "smoothed slope")
            ),
            word(
                of(s, NONSENSE, how, "with signs") < 0.2
                for how in ("slope", "smoothed slope")
                for s in SETS
            ),
        ),
        (
            "Guided backpropagation still marks the thing drawn when the labels were nonsense",
            "without signs, next to the slope's: "
            + "; ".join(
                f"{s} {of(s, NONSENSE, GUIDED[0], 'without'):.2f} and "
                f"{of(s, NONSENSE, 'slope', 'without'):.2f}"
                for s in SETS
            ),
            word(
                mark
                for s in SETS
                for mark in (
                    of(s, NONSENSE, GUIDED[0], "without") >= 0.5,
                    of(s, NONSENSE, GUIDED[0], "without") > of(s, NONSENSE, "slope", "without"),
                )
            ),
        ),
        (
            "The picture rules any product with it",
            f"clothes times two lots of noise, without signs: {noise_alike[False]:.2f}; only where the "
            f"picture is not black {not_black:.2f}",
            word([noise_alike[False] >= 0.5]),
        ),
        (
            "A single convolution with nothing learned already finds edges",
            "an edge is marked more than a flat place in "
            f"{edge_means['an edge is marked more']:.0%} of pairs, photos",
            word([edge_means["an edge is marked more"] >= 0.8]),
        ),
        (
            "The maps most like an edge detector's are the ones that fail",
            "photos, rank correlation with an edge filter: "
            + listed(at_first.sort_values(ascending=False).index, lambda how: at_first[how]),
            word(
                at_first[failed] > at_first[["slope", "smoothed slope", "GradCAM"]].max()
                for failed in GUIDED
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
| The slope and GradCAM change when the network's upper layers are wiped | photos, last layer and three blocks wiped: slope 0.02, GradCAM -0.22; small networks, all wiped: slope 0.00 (digits), -0.00 (clothes) | holds |
| Guided backpropagation and guided GradCAM hardly notice | how strongly they mark, photos, the same wiping: guided backpropagation 0.97, guided GradCAM -0.02; clothes, last layer wiped: guided backpropagation 0.84, guided GradCAM 0.30 | in part |
| Maps that end with the picture as a factor keep its look while their signs go | small networks, all wiped, without signs and with: picture times slope, digits 0.99 and -0.01; picture times slope, clothes 0.87 and -0.01; integrated gradients, digits 0.99 and -0.01; integrated gradients, clothes 0.87 and -0.01; not counted, photos, last layer and three blocks wiped: picture times slope 0.57, integrated gradients 0.37 | holds |
| Taught on shuffled labels, the slope's map is another one | 98% or more of the nonsense learned; slope: -0.02 (digits), -0.01 (clothes); smoothed slope: -0.02 (digits), 0.01 (clothes) | holds |
| Guided backpropagation still marks the thing drawn when the labels were nonsense | without signs, next to the slope's: digits 0.16 and 0.05; clothes 0.50 and 0.17 | in part |
| The picture rules any product with it | clothes times two lots of noise, without signs: 0.87; only where the picture is not black 0.31 | holds |
| A single convolution with nothing learned already finds edges | an edge is marked more than a flat place in 41% of pairs, photos | does not hold |
| The maps most like an edge detector's are the ones that fail | photos, rank correlation with an edge filter: guided GradCAM 0.31, GradCAM 0.26, smoothed slope 0.20, guided backpropagation 0.18, integrated gradients 0.06, picture times slope -0.13, slope -0.14 | in part |

## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. Where this notebook is
not quite like the paper:

- **Ten photos.** They are of the Kodak set, which has no labels, so each map is asked about the
  network's own first guess. The paper uses photos of ImageNet.
- **Weights from a file.** The network is Google's Inception v3, as in the paper, written out again
  in JAX. A wiped layer gets chance numbers as wide as its own were.
- **Small networks learn from 5,000 pictures**, not 60,000, so that the nonsense can be learned by
  heart on a processor.
- **Shorter sums.** The smoothed slope and integrated gradients take 12 pictures each, where 50 is
  usual.
- **One mark misread the paper, and is kept.** For the single convolution the list asked whether an
  edge is marked more than a flat place. The paper only reasons that it is marked differently. That
  was tried as well, and stands under "beyond it".
- **Painting over was changed once.** At first the tenth of the points marked most was covered with
  gray. Chance then did as much harm as the maps did (0.55 left, against 0.53 to 0.60), since specks
  all over a photo upset the network wherever they are, and the edge filter did little (0.77). So
  whole tiles are painted over now, where chance does less harm than the maps.

A cell that says *not tested* is one where there was nothing simple to add.

## The main claims, tested

<sub>**kind** python</sub>

```python
# @name The main claims, tested
NOTHING = ("", "not tested")
WHERE = (
    "abstract; section 3; figures 2 and 4",
    "abstract; section 3; figures 2 and 4",
    "section 3; figure 4",
    "section 4; figure 6",
    "section 4; figure 6",
    "section 5.2",
    "section 5.3; figure 7",
    "section 1; figure 1",
)
covered = blank_runs.groupby("painted over by")["share after"].mean()
at_upper = big.loc[UPPER]
BEYOND = {
    0: (
        "is the verdict the same with signs and without? photos: "
        + "; ".join(
            f"{how} {at_upper.loc[how, SIGNS[0]]:.2f} and {at_upper.loc[how, SIGNS[1]]:.2f}"
            for how in ("slope", "GradCAM", *GUIDED)
        ),
        word(
            [
                at_upper.loc["slope", "without"] < 0.2,
                at_upper.loc["GradCAM", "without"] < 0.5,
                *(at_upper.loc[how, "with signs"] >= 0.7 for how in GUIDED),
            ]
        ),
    ),
    1: (
        "then it should find what matters less well than the slope does. Share left to the answer "
        f"after painting over a tenth of the photo: guided {covered[GUIDED[0]]:.2f}, slope "
        f"{covered['slope']:.2f}, chance {covered['chance']:.2f}",
        word([covered[GUIDED[0]] >= covered["slope"] + 0.02]),
    ),
    6: (
        "is it marked differently, which is what the paper reasons? the map varies more around an edge "
        f"than around a flat place in {edge_means['an edge is marked less evenly']:.0%} of pairs",
        word([edge_means["an edge is marked less evenly"] >= 0.8]),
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
| The slope and GradCAM change when the network's upper layers are wiped | abstract; section 3; figures 2 and 4 | photos, last layer and three blocks wiped: slope 0.02, GradCAM -0.22; small networks, all wiped: slope 0.00 (digits), -0.00 (clothes) | holds | is the verdict the same with signs and without? photos: slope 0.02 and 0.33; GradCAM -0.22 and -0.22; guided backpropagation 0.99 and 0.97; guided GradCAM 0.63 and -0.02 | in part |
| Guided backpropagation and guided GradCAM hardly notice | abstract; section 3; figures 2 and 4 | how strongly they mark, photos, the same wiping: guided backpropagation 0.97, guided GradCAM -0.02; clothes, last layer wiped: guided backpropagation 0.84, guided GradCAM 0.30 | in part | then it should find what matters less well than the slope does. Share left to the answer after painting over a tenth of the photo: guided 0.59, slope 0.60, chance 0.74 | does not hold |
| Maps that end with the picture as a factor keep its look while their signs go | section 3; figure 4 | small networks, all wiped, without signs and with: picture times slope, digits 0.99 and -0.01; picture times slope, clothes 0.87 and -0.01; integrated gradients, digits 0.99 and -0.01; integrated gradients, clothes 0.87 and -0.01; not counted, photos, last layer and three blocks wiped: picture times slope 0.57, integrated gradients 0.37 | holds |  | not tested |
| Taught on shuffled labels, the slope's map is another one | section 4; figure 6 | 98% or more of the nonsense learned; slope: -0.02 (digits), -0.01 (clothes); smoothed slope: -0.02 (digits), 0.01 (clothes) | holds |  | not tested |
| Guided backpropagation still marks the thing drawn when the labels were nonsense | section 4; figure 6 | without signs, next to the slope's: digits 0.16 and 0.05; clothes 0.50 and 0.17 | in part |  | not tested |
| The picture rules any product with it | section 5.2 | clothes times two lots of noise, without signs: 0.87; only where the picture is not black 0.31 | holds |  | not tested |
| A single convolution with nothing learned already finds edges | section 5.3; figure 7 | an edge is marked more than a flat place in 41% of pairs, photos | does not hold | is it marked differently, which is what the paper reasons? the map varies more around an edge than around a flat place in 99% of pairs | holds |
| The maps most like an edge detector's are the ones that fail | section 1; figure 1 | photos, rank correlation with an edge filter: guided GradCAM 0.31, GradCAM 0.26, smoothed slope 0.20, guided backpropagation 0.18, integrated gradients 0.06, picture times slope -0.13, slope -0.14 | in part |  | not tested |

## Use it

- **Run the check before you trust a map.** It takes one wiped copy of your network, and it catches
  guided backpropagation at once.
- **Say how you compare.** With signs or without, guided GradCAM fails or passes.
- **Passing is not enough, and failing is not everything.** Others have argued about what the check
  can prove: [Yona and Greenfeld, 2021](https://arxiv.org/abs/2110.14297) on the task it is tried
  on, [Binder and others, 2023](https://arxiv.org/abs/2211.12486) on how the maps are compared.
- **Ready-made.** The authors' [code](https://github.com/adebayoj/sanity_checks_saliency), in
  TensorFlow. [Captum](https://captum.ai) has all these maps for PyTorch.
- **Cite the paper** for the idea: Adebayo and others, *Sanity Checks for Saliency Maps*, NeurIPS
  2018. Cite this notebook for the check.

*Data: weights of Inception v3 published by Google and timm, the Kodak photos, MNIST and
Fashion-MNIST.*
