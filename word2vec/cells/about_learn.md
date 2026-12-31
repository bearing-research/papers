## How to learn words without labels

Take a word from the text and guess the words around it. Give each word a short row of numbers, its
vector, and move the vectors until the guesses are good. Words that keep the same company end up
close together. This is the *skip-gram* model.

The true score of a guess compares one word with every other word there is, which takes far too
long. The paper has two ways around it:

- **False words** (the paper's *negative sampling*). For each true neighbour, draw a few words by
  chance, and learn to tell the true one from the false.
- **The tree** (*hierarchical softmax*). Put all words at the leaves of a tree, and learn only the
  turns on the way to the true neighbour. Frequent words get short paths.

*Noise contrast* (Gutmann and Hyvärinen, 2010) is the older way that false words simplify: it also
takes into account how likely each false word was to be drawn.

The third trick is to **leave out frequent words**. *The* stands next to everything and tells
little, so most of its places are skipped, by a simple rule that spares rare words.
