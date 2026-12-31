# WebShop, rebuilt

Shunyu Yao, Howard Chen, John Yang and Karthik Narasimhan, NeurIPS 2022
([paper](https://arxiv.org/abs/2207.01206)).

"I need a long clip-in hair extension which is natural looking, and price lower than 30 dollars."
Can a program go to a web shop, search, read, choose and buy the right thing? *WebShop: Towards
Scalable Real-World Web Interaction with Grounded Language Agents* built a shop to find out, with
1.18 million real products and 12,087 instructions written by people. Many tests of programs that
use the web came after it.

This notebook builds the shop again, with its search engine, its pages and its score, and sends in
the authors' own trained shoppers. Then it sends in a shopper of a few lines of code.

**What came out**

- The shop is the same. The paper's simple rule, buy the first result, gets exactly the right thing
  in 9.6% of 500 trips, as in the paper. Its score is 46.5, and 45.6 in the paper.
- So are the trained shoppers. The one that learned from people buys the right thing in 30.0% of
  trips (paper 29.1%). After learning from rewards too, it is 27.8% (paper 28.7%) with a higher
  score. All six claims that could be tested here hold.
- What goes wrong most is the choice on a product's page, such as a color or a size. The trained
  shoppers get 40 to 44% of those right.
- **A few lines of code do better than the trained shoppers** *(not in the paper)*. They open the
  first ten results, count the words that each shares with the instruction, and press the choices
  that it names. That buys the right thing in 47.0% of trips, close to the average person in the
  paper, who gets 50%. It does look at far more pages, 24 a trip against 9.
- **A small shop is an easier one** *(not in the paper)*. With 1,000 other products in place of all,
  the few lines of code go from 47 to 70%, and the trained shopper from 30 to 36%. The
  authors also give out a small shop, and scores from such a shop do not compare with those from the
  whole one.

The paper says that choosing is what holds shoppers back, and it is right. One that never chooses
wrong succeeds in 84% of trips with the plainest search. The few lines of code show that much of the
gap could be had by looking at more products and matching words.

Not tested: how well people do, a shopper that knows no language beforehand, and shopping on Amazon
and eBay.

Press **Run All**. The first run downloads 7 GB, most of it the products, and needs about 6 GB of
memory. It takes about an hour on four cores.
