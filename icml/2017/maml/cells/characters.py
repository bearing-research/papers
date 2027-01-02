# @name Handwritten characters from fifty alphabets
# @fetch background https://raw.githubusercontent.com/brendenlake/omniglot/master/python/images_background.zip
# @fetch evaluation https://raw.githubusercontent.com/brendenlake/omniglot/master/python/images_evaluation.zip
import io
import zipfile

from PIL import Image


def read_characters(*files):
    """One row for each character: twenty people drew it once each. Ink is 1 and paper 0."""
    found = {}
    for file in files:
        with zipfile.ZipFile(file) as archive:
            for name in sorted(archive.namelist()):
                if name.endswith(".png"):
                    with Image.open(io.BytesIO(archive.read(name))) as drawn:
                        small = drawn.convert("L").resize((28, 28), Image.Resampling.LANCZOS)
                        found.setdefault(name.rsplit("/", 1)[0], []).append(np.asarray(small))
    return 1 - np.array(list(found.values()), np.float32) / 255


characters = read_characters(background, evaluation)
mixed = np.random.default_rng(0).permutation(len(characters))
taught_on, kept_back = characters[mixed[:1200]], characters[mixed[1200:]]
print(f"{len(taught_on):,} characters to learn from, {len(kept_back)} kept back")
