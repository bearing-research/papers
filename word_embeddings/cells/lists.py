# @name Read the lists: pairs, occupations and people's ratings
# @fetch pairs_file https://raw.githubusercontent.com/tolga-b/debiaswe/10277b23e187ee4bd2b6872b507163ef4198686b/data/definitional_pairs.json
# @fetch equal_file https://raw.githubusercontent.com/tolga-b/debiaswe/10277b23e187ee4bd2b6872b507163ef4198686b/data/equalize_pairs.json
# @fetch gendered_file https://raw.githubusercontent.com/tolga-b/debiaswe/10277b23e187ee4bd2b6872b507163ef4198686b/data/gender_specific_seed.json
# @fetch longer_file https://raw.githubusercontent.com/tolga-b/debiaswe/10277b23e187ee4bd2b6872b507163ef4198686b/data/gender_specific_full.json
# @fetch occupations_file https://raw.githubusercontent.com/tolga-b/debiaswe/10277b23e187ee4bd2b6872b507163ef4198686b/data/professions.json
# @mount shipped data ro
import json

import numpy as np
import pandas as pd

PAIRS = json.loads(pairs_file.read_text())  # ten: she and he, her and his, ...
EQUAL_PAIRS = [[w.lower() for w in p] for p in json.loads(equal_file.read_text())]
GENDERED = set(json.loads(gendered_file.read_text()))  # gendered by definition: 218 words
# The longer list the authors made from it, used here only to choose words that are neutral.
MAYBE_GENDERED = set(json.loads(longer_file.read_text())) | {"Mary", "John"}

# Their crowd's ratings, from -1 for women to +1 for men. Turned round, so that she is up.
occupations = pd.DataFrame(
    json.loads(occupations_file.read_text()), columns=["word", "by definition", "stereotype"]
).set_index("word")
occupations = -occupations + 0.0
# The ratings of pairs like she : he, as printed in the paper's appendix, out of ten people.
rated = pd.read_csv(shipped / "analogies.csv")
occupations.sort_values("stereotype").iloc[np.r_[0:4, -4:0]].reset_index()
