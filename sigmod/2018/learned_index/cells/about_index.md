## A B-tree and a learned index

Both have the same task: here is a sorted list of keys, at which place is this one?

A *B-tree* walks down a few levels of pages. Each level tells it which page to look at next. A
*learned index* works out the place instead. If the keys were evenly spread, a straight line would
give it. They are not, so a first small model guesses roughly where the key is, and picks one of
thousands of straight lines, each learned for its own part of the keys. The line gives the place,
and the index knows by how much that line is ever off. A search in that small range does the rest.

The third is not in the paper. A *plain table* cuts the key's leading bits off and looks up where
the keys that begin so are. There is nothing to learn.
