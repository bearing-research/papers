## Foretell a number, and say how sure you are

A network that gives one number says nothing of how far off it may be. Here it gives two: the
number, and how wide a spread to expect around it. It is taught by the *log score*, which is low
only if the truth is likely under what it says. Being surely wrong costs a great deal.

Then five such networks learn from the same rows, each from its own random start. Where they agree,
the mix of the five is narrow. Where they do not, it is wide. That is a **deep ensemble**, and it is
all the paper does.

Its rival is **dropout** (Gal and Ghahramani, [2016](https://arxiv.org/abs/1506.02142)). One network
answers many times, each time with some of its numbers left out at random. How much its answers
differ says how unsure it is.
