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
