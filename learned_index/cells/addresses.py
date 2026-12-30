# @name Read a million web addresses, half of them phishing
# @fetch train https://huggingface.co/datasets/flwrlabs/fed-phishing-urls/resolve/941d45362de147c316b05d6b3b00e0aefec33448/data/train-00000-of-00001.parquet
# @fetch test https://huggingface.co/datasets/flwrlabs/fed-phishing-urls/resolve/941d45362de147c316b05d6b3b00e0aefec33448/data/test-00000-of-00001.parquet
# @fetch posts https://huggingface.co/datasets/open-index/hacker-news/resolve/c54ced5973b95d80cd934b8921f44ec8d87c3cd1/data/2024/2024-01.parquet
import numpy as np
import pandas as pd


def bare(addresses):
    """Without http:// and https://, which give away where a list came from."""
    return addresses.str.replace(r"^https?://", "", regex=True)


both = pd.concat([pd.read_parquet(path, columns=["url", "label"]) for path in (train, test)])
both["url"] = bare(both["url"])
# Two addresses are in both lists.
both = both[both.groupby("url")["label"].transform("nunique") == 1].drop_duplicates("url")
rng = np.random.default_rng(0)
phishing = rng.permutation(both.loc[both["label"] == 1, "url"].to_numpy(object))
harmless = rng.permutation(both.loc[both["label"] == 0, "url"].to_numpy(object))
links = bare(pd.read_parquet(posts, columns=["url"])["url"].replace("", None).dropna()).unique()
links = links[~pd.Series(links).isin(phishing)].astype(object)
pd.DataFrame(
    [
        {
            "addresses": name,
            "how many": len(some),
            "letters, on average": np.mean([*map(len, some)]),
        }
        for name, some in (
            ("phishing", phishing),
            ("harmless", harmless),
            ("on Hacker News", links),
        )
    ]
).round(1)
