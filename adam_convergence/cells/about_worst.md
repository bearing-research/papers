## Adam walks to the wrong end

Adam divides each step by how large the slopes have been of late. That "of late" is the trouble.
Say one slope in 101 is large and points the right way, and the other 100 are small and point the
wrong way. Adam takes one careful step forward, soon forgets how large that slope was, and takes
100 bold steps back.

The paper builds just this: a number between -1 and 1, whose slope is 1010 once in 101 steps and
-10 otherwise. All together they push toward -1. In a second problem the large slope comes by
chance, once in a hundred steps. **AMSGrad**, the paper's fix, divides by the largest average it has
ever seen. **AdamNC** lets Adam's memory grow with the number of steps.
