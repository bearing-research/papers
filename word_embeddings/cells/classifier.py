# @name Can the vectors tell which words are gendered?
from concurrent.futures import ThreadPoolExecutor

from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.svm import LinearSVC


def tell_gendered(index, vectors, gendered=GENDERED):
    """Ten times, learn from nine tenths of the words and answer for the rest."""
    truth = np.array([w in gendered for w in index])
    folds = StratifiedKFold(10, shuffle=True, random_state=0)
    plain = cross_val_predict(LinearSVC(), vectors, truth, cv=folds)
    # Few words are gendered, so for this one each of them counts for more. How strictly to
    # fit is chosen, as in the paper, inside the nine tenths.
    choose = GridSearchCV(
        LinearSVC(class_weight="balanced"),
        {"C": [0.001, 0.01, 0.1, 1]},
        scoring="balanced_accuracy",
        cv=StratifiedKFold(3, shuffle=True, random_state=0),
    )
    even = np.empty(len(truth), bool)

    def answer(fold):
        known, new = fold
        even[new] = clone(choose).fit(vectors[known], truth[known]).predict(vectors[new])

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(answer, folds.split(vectors, truth)))
    return {
        "gendered words": truth.sum(),
        "F score": f1_score(truth, plain),
        "right, both kinds counting the same, %": 100 * balanced_accuracy_score(truth, even),
    }


telling = pd.DataFrame({name: tell_gendered(*e) for name, e in original.items()}).T
telling.round(3).rename_axis("embedding").reset_index()
