# @name Photos, and pictures of text
# @fetch photos_file https://huggingface.co/datasets/danjacobellis/kodak/resolve/8ad2123f7cc141390636df3632dda7c77a7914b1/data/validation-00000-of-00001.parquet
# The Kodak set: 24 photos often used to compare ways of storing pictures, here the middle 512 by
# 512 points of each. The authors take the same from another set of photos. Their pictures of text
# are not published; these are drawn from their description: words of letters by chance, in sizes
# and colors by chance, on white.
import io

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

SIDE = 512
LETTERS = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")


def photo_of(stored):
    photo = Image.open(io.BytesIO(stored)).convert("RGB")
    left, upper = (photo.width - SIDE) // 2, (photo.height - SIDE) // 2
    return np.asarray(photo.crop((left, upper, left + SIDE, upper + SIDE)), np.float32) / 255


def text_of(seed):
    rng = np.random.default_rng(seed)
    page = Image.new("RGB", (SIDE, SIDE), "white")
    pen = ImageDraw.Draw(page)
    for _ in range(12):
        word = "".join(rng.choice(LETTERS, rng.integers(3, 9)))
        size, color = int(rng.integers(40, 140)), tuple(int(c) for c in rng.integers(0, 256, 3))
        where = tuple(int(c) for c in rng.integers(-60, 460, 2))
        pen.text(where, word, fill=color, font=ImageFont.load_default(size))
    return np.asarray(page, np.float32) / 255


stored_photos = pq.read_table(photos_file)["image"].to_pylist()
all_pictures = {
    "photos": np.stack([photo_of(stored["bytes"]) for stored in stored_photos]),
    "text": np.stack([text_of(seed) for seed in range(24)]),
}
{name: pictures.shape for name, pictures in all_pictures.items()}
