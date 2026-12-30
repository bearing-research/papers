# The Case for Learned Index Structures, rebuilt

*The Case for Learned Index Structures* (Kraska, Beutel, Chi, Dean and Polyzotis, SIGMOD 2018,
[arXiv:1712.01208](https://arxiv.org/abs/1712.01208)): an index says where a key is, so a model
learned from the keys can do its work, smaller and faster. The learned index, a B-tree, the hash and
the Bloom filter, compiled with Numba and tested on up to 50 million keys.

The first run reads 330 MB. The rest takes about 20 minutes on four cores.

## What came out

How many times as fast as the best B-tree the best learned index is:

| Keys | Paper | Here, lookups overlapping | Here, one at a time |
|---|---|---|---|
| Longitudes | 3.2 | 1.4 | 1.2 |
| Times (the paper: of web requests, here: of edits to a map) | 2.1 | 1.3 | 1.0 |
| Log-normal | 1.8 | 2.0 | 1.7 |

- **How much it helps depends on what comes next.** In a loop over many keys a processor starts the
  next lookups before the last is done. If a program needs each answer first, most of the gain is
  gone.
- **It is small.** One that is as fast as the B-tree can be 11 and 13 times smaller on longitudes
  and log-normal keys, and 3 times on edit times.
- **The hybrid**, which gives the parts that are hard to learn to small B-trees, is never slower
  than a B-tree, as the paper says.
- **A plain table on the key's leading bits is a serious rival** *(not in the paper)*. On the edit
  times it is as fast or faster, with nothing learned.
- **As a hash function it was no better than chance** on any of our three sets. It helps where keys
  come in runs, as in made-up keys by the paper's own recipe.
- **The Bloom filter for phishing addresses is 54% smaller** at 1% false positives, where the paper
  has 36%. On links from another place it is wrong twice as often as promised, and its network
  takes 21 microseconds an address, a plain filter 0.13.

None of the paper's data is public, so these are stand-ins, and fewer keys.

## What it shows

- **Compiled code across cells.** The searches are compiled with Numba in one cell and used in the
  next ones.
- **Reading a part of a large file.** Two columns of 17 million places, without the rest.
- **Caching.** Change the Bloom filter, and the ten minutes of timings are not run again.

## Data

© [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, as
[linked by Wikimedia](https://huggingface.co/datasets/wikimedia/linked-openstreetmap-wikidata-wikipedia-wikivoyage);
[Federated Phishing URLs](https://huggingface.co/datasets/flwrlabs/fed-phishing-urls);
[Hacker News](https://huggingface.co/datasets/open-index/hacker-news) links of January 2024.
