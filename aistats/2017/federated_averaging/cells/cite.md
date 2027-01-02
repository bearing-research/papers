## Use it

- **Let clients do more between rounds.** With all kinds of digits at each client, small batches and
  a few passes need up to 29 times fewer rounds, and ten clients in place of one need 4 times fewer.
  With two kinds at each, it is the other way round: 4 times and 6.
- **Tune the step size again** for each setting, and watch for clients whose data differ much.
- **Further on.** [Li and others, 2018](https://arxiv.org/abs/1812.06127) hold the clients back from
  drifting apart. [Li and others, 2019](https://arxiv.org/abs/1907.02189) prove when averaging gets
  there.
- **Averaging is not privacy.** What a client sends can still tell something about its data. The
  paper says so and leaves it for later.
- **Cite the paper** for the idea: McMahan and others, *Communication-Efficient Learning of Deep
  Networks from Decentralized Data*, AISTATS 2017. Cite this notebook for the check.

*Data: MNIST.*
