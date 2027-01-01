# @name Handwritten characters from fifty alphabets
# @fetch background https://raw.githubusercontent.com/brendenlake/omniglot/master/python/images_background.zip
# @fetch evaluation https://raw.githubusercontent.com/brendenlake/omniglot/master/python/images_evaluation.zip
import io
import zipfile

import numpy as np
import pandas as pd
from PIL import Image


def read_characters(*files):
    """One row for each character, which twenty people drew once each, and its alphabet. Ink is 1
    and paper 0."""
    found = {}
    for file in files:
        with zipfile.ZipFile(file) as archive:
            for name in sorted(archive.namelist()):
                if name.endswith(".png"):
                    with Image.open(io.BytesIO(archive.read(name))) as drawn:
                        small = drawn.convert("L").resize((28, 28), Image.Resampling.LANCZOS)
                        found.setdefault(name.rsplit("/", 1)[0], []).append(np.asarray(small))
    drawings = 1 - np.array(list(found.values()), np.float32) / 255
    return drawings, np.array([name.split("/")[1] for name in found])


characters, alphabets = read_characters(background, evaluation)
draw = np.random.default_rng(0)
mixed = draw.permutation(len(characters))
taught_on, kept_back = mixed[:1200], mixed[1200:]

# Another split, to see what a new alphabet costs. Of some alphabets, half of the characters are
# for the test. One network never sees these alphabets. The other sees their other half.
strange = draw.permutation(np.unique(alphabets))[:13]
inside = np.flatnonzero(np.isin(alphabets, strange))
inside = draw.permutation(inside)
half = len(inside) // 2
strange_test, strange_seen = inside[:half], inside[half:]
without = draw.permutation(np.flatnonzero(~np.isin(alphabets, strange)))
with_some = np.concatenate([without[len(strange_seen) :], strange_seen])
pd.DataFrame(
    [
        {"characters": name, "how many": len(some), "alphabets": len(set(alphabets[some]))}
        for name, some in (
            ("to learn from", taught_on),
            ("kept back", kept_back),
            ("of strange alphabets, for the test", strange_test),
            ("to learn from, no strange alphabet", without),
            ("to learn from, other characters of theirs too", with_some),
        )
    ]
)
