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
