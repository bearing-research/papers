# WebShop, rebuilt

*WebShop: Towards Scalable Real-World Web Interaction with Grounded Language Agents* (Yao, Chen,
Yang and Narasimhan, NeurIPS 2022, [arXiv:2207.01206](https://arxiv.org/abs/2207.01206)): can a
program take an instruction, search a web shop, read, choose, and buy the right thing? Here is the
whole shop, 1.18 million products, with its search engine and its score. The authors' trained
shoppers go in, written out in JAX, and so does a shopper of a few lines of code.

The first run downloads 7 GB and needs about 6 GB of memory. It takes about an hour on four cores.

![Who buys exactly the right thing, here and in the paper](results/1.png)

## What came out

Exactly the right thing was bought, in percent of 500 trips:

| | The paper | Here |
|---|---|---|
| Simple rule: buy the first result | 9.6 | 9.6 |
| Trained on people's trips | 29.1 | 30.0 |
| The same, then on rewards | 28.7 | 27.8 |
| Never chooses wrong, plain search | 85.4 | 84.0 |
| A few lines of code that match words | | 47.0 |

- **The paper holds up,** on all six main claims that could be tested here.
- **A few lines of code do better than the trained shoppers** *(not in the paper)*. They open ten
  products, count the words that each shares with the instruction, and press the choices that it
  names. The average person in the paper gets 50%. They look at 24 pages a trip, and the trained
  shopper at 9.
- **A small shop is an easier one** *(not in the paper)*. With 1,000 other products in place of all,
  the few lines of code get 70%, and the trained shopper 36%. The authors also give
  out a small shop, and scores from such a shop do not compare with those from the whole one.

Not tested: how well people do, a shopper that knows no language beforehand, and shopping on Amazon
and eBay.

## What it shows

- **`# @fetch`** keeps the models and instructions. The products are one file of 5.5 GB, over its
  limit, so the first cell downloads and checks that itself.
- **Caching.** The searches and every shopper's 500 trips are stored results. Send in a shopper of
  your own, and only that one goes shopping.

## Data

Products, instructions and trained models by the [authors of
WebShop](https://github.com/princeton-nlp/WebShop), the products from a [copy on Hugging
Face](https://huggingface.co/datasets/YWZBrandon/webshop-data).
