## Digits and film reviews

Two problems with one best answer, so only the way there differs: tell ten digits apart, and tell
good film reviews from bad ones by which of 10,000 words they use, half of the words left out at
random each time. The second is what AdaGrad was made for, as most words are rare.

The paper says that each step was divided by the root of the count of steps so far. AdaGrad does
that by itself, so it would shrink its steps twice. Every method therefore runs both ways, with
ten step sizes from 0.0003 to 10, and SGD with two momentums. The tables take the best, by
training cost. The paper went over the reviews about 175
times, this does so 60 times.
