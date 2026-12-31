# Understanding Black-box Predictions via Influence Functions, rebuilt

Pang Wei Koh and Percy Liang, ICML 2017, best paper
([paper](https://arxiv.org/abs/1703.04730)).

A model learns from thousands of examples and then says something odd. Which of them made it say
so? You could take each one out and learn again. *Understanding Black-box Predictions via Influence
Functions* brought an old formula from statistics that says what would happen, without learning
again, and made it work for models with thousands of weights and more. It then used it to explain
models, to find out why one fails, and to find wrong labels.

This notebook writes the formula out, and checks it the honest way: it takes examples out, one at a
time, and learns again. Then it does the same where the paper stopped, with large groups of
examples, other patients and other mail.

**What came out**

- For a simple classifier the formula is as good as exact. For 2,500 pictures of digits, each
  really taken out, the correlation with what happened is above 0.9999. The quick way, which looks
  at 50,000 pictures drawn at random, some of them twice, gets 0.99 to 1.00.
- For a small neural network it gets the order right, 0.91 where the paper has 0.86, but says too
  much. What happened was about 0.6 times what it said. Each picture was followed for 1,000 more
  steps, not the paper's 30,000, and the change was still growing. In deeper networks it is known
  to break down ([Basu and others, 2021](https://arxiv.org/abs/2006.14651)).
- Neither closeness nor the loss is enough. Pictures that look like the new one have a correlation
  of only 0.17 with what taking them out does.
- Four children among 20,000 patients make a model wrong about almost every other child, and the
  formula puts those four first for 99% of them. It does so for all 29 other small groups tried.
  How strong this is depends on how the columns are scaled, which the paper does not say. With one
  choice the model is not misled at all, and with another the four are 45 times ahead of the next,
  close to the paper's 30 to 40.
- It finds wrong labels in mail better than the loss does, 55 against 45% after a tenth is checked.
  That depends on a setting the paper does not give. With the weights held back 1,000 times as
  firmly, the loss finds more.
- That setting matters more than the checking. Held back 100 times as firmly, and with no mail
  checked at all, the model tells 95.7% of new mail right. At the paper's setting, checking a tenth
  of the mail by influence gets it to 94.0%.
- For large groups it says far too little. Take out the tenth of the pictures that helped a digit
  the most, and the loss goes up more than twice as much as the formula says. For a tenth drawn at
  random it is about right. [Koh and others (2019)](https://arxiv.org/abs/1905.13289) found that for
  groups the formula says too little, yet puts them in the right order.

Not tested: the paper's photos of dogs and fish. On them it compares two kinds of model, and changes
training pictures in a way nobody can see to turn an answer round.

Press **Run All**. The first run downloads 66 MB. The rest takes about 40 minutes on four cores.
