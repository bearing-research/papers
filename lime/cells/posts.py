# @name Newsgroup posts, and web pages on the same two subjects
# @fetch news_posts https://ndownloader.figshare.com/files/5975967
# @fetch web_pages https://raw.githubusercontent.com/marcotcr/lime-experiments/0299269e44aa8dcb5c9a29ab1d78b702e6cbf122/religion_dataset.tar.gz
import tarfile

from sklearn.model_selection import GridSearchCV


def texts_in(archive, folder):
    """The text of each file in one folder of an archive, in the order of their names."""
    with tarfile.open(archive) as files:
        inside = sorted(
            (f for f in files if f.isfile() and f.name.startswith(folder)), key=lambda f: f.name
        )
        return [files.extractfile(f).read().decode("latin-1") for f in inside]


def body(post):
    """A post without its header, what it quotes, and its last paragraph, often a signature.
    The same as scikit-learn's `remove=("headers", "footers", "quotes")`."""
    quoted = r"(writes in|writes:|wrote:|says:|said:|^In article|^Quoted from|^\||^>)"
    lines = post.partition("\n\n")[2].split("\n")
    lines = "\n".join(line for line in lines if not re.search(quoted, line)).strip().split("\n")
    empty = [i for i, line in enumerate(lines) if not line.strip().strip("-")]
    return "\n".join(lines[: empty[-1]] if empty and empty[-1] else lines)


SUBJECTS = ("alt.atheism", "soc.religion.christian")
posts = {
    part: [texts_in(news_posts, f"20news-bydate-{part}/{subject}/") for subject in SUBJECTS]
    for part in ("train", "test")
}
pages = [texts_in(web_pages, f"{subject}/") for subject in ("atheism", "christianity")]


def labels(groups):
    return np.repeat(np.arange(len(groups)), [len(g) for g in groups])


def judge_posts(clean):
    """Tune an SVM on the posts, and see how often it is right on later posts and on web pages."""
    old, new = ([[clean(t) for t in group] for group in posts[p]] for p in ("train", "test"))
    counter = CountVectorizer(lowercase=False, binary=True, dtype=np.float32)
    x = counter.fit_transform(sum(old, []))
    search = GridSearchCV(SVC(), {"C": [10, 100, 1000], "gamma": [0.0001, 0.001]}, cv=5)
    search.fit(x, labels(old))
    right = search.predict(counter.transform(sum(pages, []))) == labels(pages)
    return {
        "counter": counter,
        "x": x,
        "model": search,
        "later posts": 100 * search.score(counter.transform(sum(new, [])), labels(new)),
        "atheist pages": 100 * right[labels(pages) == 0].mean(),
        "Christian pages": 100 * right[labels(pages) == 1].mean(),
    }


judged = {"as they are": judge_posts(str), "only what was written": judge_posts(body)}
posts_table = pd.DataFrame(
    [
        {"posts": name} | {k: v for k, v in kit.items() if k.endswith(("posts", "pages"))}
        for name, kit in judged.items()
    ]
)
# The paper has as many pages of either kind, so both count the same.
posts_table["web pages"] = posts_table[["atheist pages", "Christian pages"]].mean(axis=1)
posts_table["the paper, later posts"], posts_table["the paper, web pages"] = (
    [94.0, 88.6],
    [57.3, 69.0],
)
posts_table.round(1)
