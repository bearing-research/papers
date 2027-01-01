## Which model is better?

Ten artificial words are added that hint at the answer in the training reviews and not in new ones.
Two forests are then found that look equally good on held-out reviews, while one is at least 5
points better on new ones: it leans less on the artificial words. A simulated user looks at a few
explanations of each, marks the artificial words in them, and picks the model with fewer
predictions that hang on those.

Two more users need no explanations. One adds up the weight that a forest's own *importances* give
the artificial words. The other knows *the true count*: how many predictions change when the
artificial words are taken out. That is what a perfect explanation would show.

The paper picks the reviews to look at in two ways: at random, or the few whose explanations
together cover the most (*submodular*). It runs 800 pairs, this runs 240.
