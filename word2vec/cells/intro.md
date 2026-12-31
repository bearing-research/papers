# Distributed Representations of Words and Phrases, rebuilt

Tomas Mikolov, Ilya Sutskever, Kai Chen, Greg Corrado and Jeffrey Dean, NeurIPS 2013
([paper](https://arxiv.org/abs/1310.4546)).

Give every word a short row of numbers, and move them until each word can tell which words stand
near it. Then *king − man + woman* lands near *queen*. This paper, known by its program *word2vec*,
made the idea fast enough for billions of words, with three tricks that are still in use: a few
false words in place of the whole dictionary, a tree of words, and skipping most of the frequent
words.

This notebook writes the three tricks out in Python, learns from 20 million words of Wikipedia, and
asks the authors' own questions. The paper learned from a billion words of news, which are not
public. So every score here is lower than in the paper, and the question is only which way is
better.

**What came out**

- **More text is what counts.** Each doubling, from 2.4 to 20 million words, adds more right answers
  than another way to learn does. With false words it goes from 2.0 to 26.6%, with the tree from 4.2
  to 29.9%.
- **The ways to learn hardly differ on a text this short,** 29 to 32% with all words. Fifteen false
  words are a little better than the tree, five are not. Noise contrast, the older way that the
  paper beats, is ahead of false words here.
- **Skipping frequent words** makes learning about twice as fast. It helps the tree and fifteen
  false words by about 1.5 points, and costs the others 1.5 to 2.5. The paper's own bar, set for a
  billion words, leaves too little to learn from here, and the score falls to 9%.
- **The famous power 3/4** for drawing false words is far better than even odds, 27.5 against 14.9%.
  But drawing them as often as they come does just as well, 27.7%.
- **Phrases need more text.** At best 4% of the questions about them are answered right. Two words
  added up land near the wanted one 18% of the time, for example *mexico + currency* near *peso*.
  Neither word alone ever does.
- **Counting does well too** *(not in the paper)*. A table of which words stand near each other,
  made small with textbook algebra, gets 38.6% on the questions about frequent words, where five
  false words get 39.7 and fifteen get 47.4%.
  [Levy, Goldberg and Dagan](https://aclanthology.org/Q15-1016/) showed in 2015 how close the two
  can be.

Press **Run All**. The first run downloads 420 MB. The rest takes about an hour on four cores.
