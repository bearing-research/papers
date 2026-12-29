## Ten tasks

Can it go on? The paper goes to ten tasks, against training with *dropout*, which had come
out best before ([Goodfellow et al., 2013](https://arxiv.org/abs/1312.6211)).

Two things differ here. The paper trains 100 passes over the pictures for every task, on
networks of up to 2,000 units a layer, and picks the best of 50 settings. Here it is 4 passes
with 400 units, and settings from short trials: learning rates from 0.02 to 0.5 for each
method, and strengths of 1 to 300 for EWC.
