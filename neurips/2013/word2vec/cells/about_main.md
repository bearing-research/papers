## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. One mark became
stricter: so few phrases are answered right that the tree now has to lead by more than chance gives.
What differs from the paper, and what was settled later:

- **The text.** The paper learned from a billion words of Google's own news, which are not public.
  Here it is 20 million words of Wikipedia, gone through four times. So the scores are lower, and
  what counts is which way is better.
- **The bar for frequent words** is ten times as high as the paper's. In trials on ten million words
  the paper's bar left too little to learn from, as one more table shows for this text.
- **Four times through the text**, where a billion words need one. In a trial, 80 million words read
  once did about as well on single words, and no better on phrases.
- **The vectors** have 100 numbers, not 300, for time.
- **More text** goes twice as far with each step here, up to the whole text. The paper went to 33
  billion words, with other settings, and compared with 6 billion.
- **The rest is the paper's**: five words to each side, words seen fewer than five times dropped.
  The first size of the steps, 0.025, is that of the authors' program.
- **Two starts** for each way. Several threads change the same vectors at once, as in the authors'
  program, so a second run gives slightly other numbers.
