## It is not only networks

The paper then shows the same puzzle in something much simpler. Compare a new picture with every
training picture, and let the most similar ones count most. How much each one counts is set so that
every training label comes out exactly right. That is one table of numbers and one set of
equations: a *kernel* method, from long before deep learning.

It remembers everything, wrong labels too, and has nothing to hold it back. It should do badly,
and it does not.

The table for 60,000 digits takes 30 GB in the paper. Half of it is a mirror image, and shorter
numbers do, so here it takes 8 GB. The two cells below need about 10 GB of free memory.
