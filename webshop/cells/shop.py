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
