### A loss with a corner

A support vector machine does not care about a picture that is far enough on the right side, and
starts to care at once when it is not. A loss with such a corner has no second derivative there, so
the formula breaks down. The paper rounds the corner a little, for the formula only. The machine
still learns with the corner.
