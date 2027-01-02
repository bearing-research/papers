## Explaining one prediction

LIME leaves out words of a text at random, thousands of times, and asks the model each time. Then
it fits a line to the answers, in which texts closer to the whole one count more. The ten words
with a place in that line are the explanation.

The paper compares it with three others. *Parzen* copies the whole model by a vote of the training
texts, and takes the words with the steepest slope. *Greedy* takes out the word that supports the
prediction most, again and again. *Random* picks ten words. This notebook adds a fourth: take each
word out once, and keep the ten that move the prediction most, up or down.
