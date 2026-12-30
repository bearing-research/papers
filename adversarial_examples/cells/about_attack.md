## The attack

Move every pixel by the same small amount, up or down, whichever way makes the loss larger. That is
the *fast gradient sign method*: one pass through the network and one back. Pixels go from 0 to 1,
and the paper moves them by 0.25. These digits are ink or no ink, so they stay easy to read.

Training against it is as short. Attack each picture with the network as it is now, and train half
on the picture and half on the attacked one.
