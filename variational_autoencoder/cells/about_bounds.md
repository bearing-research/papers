## Against wake and sleep

The older way to teach such a pair of networks is *wake and sleep* (Hinton and others, 1995).
Awake, the encoder guesses, and the decoder learns to draw the picture from that. Asleep, the
decoder dreams up a picture, and the encoder learns what it was dreamt from. Each has its own aim,
and together they do not go up on any one thing.

Both learn here from the same 50,000 digits, with the same networks and the paper's settings: 500
hidden units, batches of 100, Adagrad with the best of three step sizes. The paper goes on to 100
million digits seen, and this notebook stops at 10 million. All the numbers are nats per digit, and
higher is better.
