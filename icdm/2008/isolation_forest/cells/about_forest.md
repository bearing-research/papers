## The forest

A tree takes 256 rows, picks a column at random and cuts it at a random place between its smallest
and largest value. Each side is cut again, until every row is alone or the tree is eight cuts deep.
A hundred such trees are a forest, and a row's score comes from how many cuts it takes on average to
reach it: near 1 for few, about 0.5 if it is like all the others.
