## How likely is a digit?

The bound is only a bound. With three hidden numbers the true value, $\log p(x)$, can be worked out
closely, and then a third way can be compared, which has no encoder at all. *Monte Carlo EM* moves a
guess about for each digit until it fits, and teaches the decoder with that.

The paper estimates $\log p(x)$ by averaging over draws from the posterior. That average is known
to be unreliable ([Neal,
2008](https://radfordneal.wordpress.com/2008/08/17/the-harmonic-mean-of-the-likelihood-worst-monte-carlo-method-ever/)),
so here a grid finds where the hidden numbers can be, and weighted draws from around there do the
rest.
