## Use it

- **Your own text.** `numbered` takes a Parquet file with a column `text`. `learn(Way(), text)`
  gives a vector for each word, on your own processor.
- **Try a way of your own.** `Way(many=10, size=200, window=8)` changes what it says and nothing
  else.
- **With a short text,** try the tree as well, and do not leave out too much.
- **Cite the paper** for the ideas: Mikolov, Sutskever, Chen, Corrado and Dean, *Distributed
  Representations of Words and Phrases and their Compositionality*, NeurIPS 2013. Cite this notebook
  for the check. The questions are from the [authors' code](https://github.com/tmikolov/word2vec).

*Data: [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), the English articles of
November 2023, by its authors, under CC BY-SA 4.0.*
