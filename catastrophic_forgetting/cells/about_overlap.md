## Do tasks share weights?

The paper's last question about digits: does EWC give each task its own weights, or do tasks
share them? It trains a deeper network on two tasks, and compares which weights matter for each.
1 means the two lean on the same weights, 0 on entirely different ones.

The tasks differ by a little, with only a square of 8 x 8 pixels in the middle shuffled, or by a
lot, with 26 x 26 of the 28 x 28.
