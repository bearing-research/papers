## Does it find what the model used?

Two models show their own reasons: a logistic regression that looks at ten words at most, and a
decision tree. So for these it is known which words of a review were used, and the test counts how
many of them an explanation has.

At times a tree gives the same answer whatever is left out. Then there is nothing to fit, and LIME
has no words to show. In that case the authors' code returns every word of the review, which finds
all that the tree used. The table has both ways to count.
