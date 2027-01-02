# Neural Collaborative Filtering, rebuilt

*Neural Collaborative Filtering* (He, Liao, Zhang, Nie, Hu and Chua, WWW 2017,
[arXiv:1708.05031](https://arxiv.org/abs/1708.05031)).

To guess which film somebody will like, one gives each person and each film a list of numbers and
multiplies the two. The paper asks why it should be a multiplication, puts a small network in its
place, and joins the two. It is one of the most cited papers on recommending.

It is also one of the most argued about. Rendle and others
([2020](https://arxiv.org/abs/2005.09683)) tuned the plain multiplication with care, and it won.
Here both sides run on the same films, from the same split, chosen in the same way.
