## Use it

- **Your own embedding.** Make a dictionary from each word to its row, and `unit(vectors)` for the
  rows. `gender_direction`, `lean`, `hard_debias` and `soft_debias` take those two. The ten pairs
  have *Mary* and *John* with capitals; pass your own `pairs` if yours has none.
- **If you use the hard fix**, try `equal_pairs=[]`. It leaves the neutral words as clean, and
  keeps the family analogies.
- **If you use the soft fix**, do not take the strength from the paper. Try a few, as in *How
  strong must the soft fix be?*
- **If you test a fix** by asking whether the bias can still be told, run `still_told` on random
  directions too, and compare.
- **Another bias.** Pass your own `pairs`, the words not to change as `gendered`, and
  `equal_pairs`.
- **Cite the paper** for the ideas: Bolukbasi, Chang, Zou, Saligrama and Kalai, *Man is to
  Computer Programmer as Woman is to Homemaker? Debiasing Word Embeddings*, NeurIPS 2016. Cite
  this notebook for the check.

*Data: the Google News vectors (Mikolov et al., 2013, Apache 2.0) from
[a copy on Hugging Face](https://huggingface.co/NathaNn1111/word2vec-google-news-negative-300-bin);
[GloVe](https://huggingface.co/stanfordnlp/glove) (Pennington, Socher and Manning, 2014, public
domain); word lists and ratings from the authors'
[debiaswe](https://github.com/tolga-b/debiaswe) (MIT) and the paper's appendix; tests from
[eval-word-vectors](https://github.com/mfaruqui/eval-word-vectors),
[ngram2vec](https://github.com/zhezhaoa/ngram2vec) and
[word2vec](https://github.com/tmikolov/word2vec).*
