### On eight tables

The tables, the size of the networks, the 40 rounds of learning and the 20 random splits are as in
the paper, which took them from earlier work. Each way first chooses how fast to learn, on rows held
back from the ones to learn from. Dropout also chooses how much to leave out and how much noise to
expect.

*Surprise* is minus the log likelihood of a new row. Low is good, and it can be below zero.
