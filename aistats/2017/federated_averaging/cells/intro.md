# Federated Averaging, rebuilt

*Communication-Efficient Learning of Deep Networks from Decentralized Data* (McMahan, Moore, Ramage,
Hampson and Agüera y Arcas, AISTATS 2017, [arXiv:1602.05629](https://arxiv.org/abs/1602.05629)).

Photos and messages on phones would teach a network a lot, but people do not want to send them
anywhere. So send the network to the phones. Each phone teaches its copy a little on its own data,
and the server takes the average of the copies. This is where the words *federated learning* come
from.

What costs time here is not computing but sending. So the paper counts rounds, and the question is
how much work a phone can do between two rounds before the average stops making sense.
