# Debiasing word embeddings, rebuilt

Tolga Bolukbasi, Kai-Wei Chang, James Zou, Venkatesh Saligrama and Adam Kalai, NeurIPS 2016
([paper](https://arxiv.org/abs/1607.06520)).

A word embedding turns each word into a list of numbers, learned from which words appear near
which. *Man is to Computer Programmer as Woman is to Homemaker? Debiasing Word Embeddings*
showed that the most used one had also learned who is expected to do what, that this lies mostly
along one direction, and that the direction can be taken out.

This notebook rebuilds the measures and both fixes, checks them on the paper's own embedding and
on a second one, and then asks what the paper did not: what the fix costs, and how much of the
bias is left.

**What came out**

- Most of the paper can be rebuilt almost to the digit. All 296 pairs of words printed in its
  appendix, 148 before the fix and 148 after, come out of this code. Its three test scores do
  not: they are 14 to 18 points higher here, though the fix changes them as little.
- The title's answer needs a rule. *Homemaker* comes back only because the words in the question
  are ruled out. Without that rule the answer is *computer programmer*, and 98% of occupations
  give themselves.
- Taking the direction out costs almost nothing on the paper's tests. It does cost 6 to 7 points
  on analogies about family, such as *brother : sister*, and nearly all of that comes from one step
  that can be skipped.
- The softer fix does next to nothing at the strength the paper gives: 99.9% of the bias stays.
- After the fix, a program can still tell which way a word leaned, 93 to 95% of the time. That is
  known, and is often read as proof that the bias is still there. But take out the difference of
  two random words, and its two sides can be told about as well. So this test says little about
  gender.
- People's own ratings of occupations are a better test, and they say that much is left. Taught
  the ratings of some occupations, a model guesses those of others at a rank correlation of 0.61
  and 0.53 in the two debiased embeddings. As trained it was 0.73 and 0.71.

That debiased words can still be told apart was shown by
[Gonen and Goldberg (2019)](https://arxiv.org/abs/1903.03862), and that such analogies rule out
their own words by [Nissim, van Noord and van der Goot (2020)](https://arxiv.org/abs/1905.09866).
We found no earlier use of random directions to check the first of these, though
[Haghighatkhah et al. (2022)](https://arxiv.org/abs/2212.04273) use them for other measures.

Some words in the tables are stereotypes or rude. They are the embeddings' and the paper's.

Press **Run All**. The first run downloads 120 MB. The rest takes about three minutes on four
cores.
