## Use it

- **Your own keys.** `learned(keys, kind, first_model(kind, keys), 1_000)` builds an index over
  sorted whole numbers, and `in_learned` looks a key up. It cannot take new keys. Later designs
  can, such as [ALEX](https://arxiv.org/abs/1905.08898).
- **Time it the way you will use it.** A loop over many keys flatters every index, and learned ones
  most.
- **Try a table of leading bits first.** If your keys are spread fairly evenly, it is a few lines,
  and there is nothing to train.
- **Look at your keys before you hash with a model.** It helps if they come in runs, such as numbers
  given out one after another. If they look like random draws, no model can beat chance: the gaps
  between them are random too.
- **Test a learned Bloom filter on what it will be asked,** not on more of what it learned from.
- **Cite the paper** for the idea: Kraska, Beutel, Chi, Dean and Polyzotis, *The Case for Learned
  Index Structures*, SIGMOD 2018. That waiting costs learned indexes most is in Marcus and others,
  [*Benchmarking Learned Indexes*](https://arxiv.org/abs/2006.12804), and when a model hashes better
  is in Sabek and others,
  [*When Are Learned Models Better Than Hash Functions?*](https://arxiv.org/abs/2107.01464) Cite
  this notebook for the check.

*Data: © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, as
[linked by Wikimedia](https://huggingface.co/datasets/wikimedia/linked-openstreetmap-wikidata-wikipedia-wikivoyage);
[Federated Phishing URLs](https://huggingface.co/datasets/flwrlabs/fed-phishing-urls); and
[Hacker News](https://huggingface.co/datasets/open-index/hacker-news) links of January 2024.*
