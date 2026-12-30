# @name Can the vectors tell which words are gendered?
from concurrent.futures import ThreadPoolExecutor

from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.svm import LinearSVC


def tell_gendered(index, vectors, gendered=GENDERED):
    """Ten times, learn from nine tenths of the words and answer for the rest."""
    truth = np.array([w in gendered for w in index])
    folds = StratifiedKFold(10, shuffle=True, random_state=0)
    plain = cross_val_predict(LinearSVC(), vectors, truth, cv=folds)
    # Few words are gendered, so for this one each of them counts for more.
    even = LinearSVC(C=0.01, class_weight="balanced")
    even = cross_val_predict(even, vectors, truth, cv=folds)
    return {
        "gendered words": truth.sum(),
        "F score": f1_score(truth, plain),
        "right, both kinds counting the same, %": 100 * balanced_accuracy_score(truth, even),
    }


with ThreadPoolExecutor(2) as pool:
    told = pool.map(lambda e: tell_gendered(*e), original.values())
    telling = pd.DataFrame(dict(zip(original, told, strict=True))).T
telling.round(3).rename_axis("embedding").reset_index()
