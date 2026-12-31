# @name Four children in twenty thousand patients
# @fetch patients_file https://huggingface.co/datasets/edithatogo/uci-diabetes-130-us-hospitals/resolve/3fb7f71669f644b0e6bbd2a8069517e0c373c4bf/data/encounters.parquet
patients = pd.read_parquet(patients_file)
back_soon = patients["readmitted"].astype(str).to_numpy() == "<30"
# Diagnoses, payers and specialties have hundreds of values each, and are left out.
NUMBERS = [name for name in patients if name.startswith(("time_", "num_", "number_"))]
KINDS = ["race", "gender", "age", "admission_type_id", "discharge_disposition_id"]
KINDS += ["admission_source_id", "max_glu_serum", "A1Cresult"]
KINDS += [*patients.loc[:, "metformin":"diabetesMed"]]
told = pd.concat(
    [
        patients[NUMBERS].astype(float),
        pd.get_dummies(patients[KINDS].astype(str), prefix_sep=": ", dtype=float),
    ],
    axis=1,
)
told = told.loc[:, told.std() > 0]


def mismatch(group, seed=0, size=20000):
    """Learn from as many patients who came back within 30 days as who did not. Of one group, keep
    three who did and one who did not, so that the model gets the rest of the group wrong. Which
    patients does the formula blame for that?"""
    rng = np.random.default_rng(seed)
    group, others = np.flatnonzero(group), np.flatnonzero(~group)
    back, stayed = (group[back_soon[group] == b] for b in (True, False))
    kept = np.concatenate([rng.permutation(back)[:3], rng.permutation(stayed)[:1]])
    half = (size - 4) // 2
    rest = [rng.permutation(others[back_soon[others] == b])[:half] for b in (True, False)]
    learn = np.concatenate([kept, *rest])
    middle, spread = told.iloc[learn].mean(), told.iloc[learn].std().replace(0, 1)
    ready = np.c_[(told - middle) / spread, np.ones(len(told))]
    model = Two(ready[learn], np.where(back_soon[learn], 1.0, -1.0))
    new = np.setdiff1d(stayed, kept)
    misled = new[ready[new] @ model.weights > 0]
    if not len(misled):
        return {"new ones": len(new), "of them wrong": 0}
    directions = np.linalg.solve(model.hessian, ready[misled].T)
    blame = abs((model.x @ directions) * model.wrong[:, None])
    four, next_most = blame[:4], blame[4:].max(axis=0)
    names = pd.Series(abs(model.weights[:-1]), told.columns)
    return {
        "new ones": len(new),
        "of them wrong": len(misled),
        "the four come first, %": 100 * (four.min(axis=0) > next_most).mean(),
        "times the next": np.median(four.mean(axis=0) / next_most),
        "least of the four, times the next": np.median(four.min(axis=0) / next_most),
        "weights": names,
    }


children = mismatch(told["age: [0-10)"].to_numpy() == 1)
child_weight = children.pop("weights")
larger_weights = int((child_weight > child_weight["age: [0-10)"]).sum())
pd.DataFrame([children]).round(1)
