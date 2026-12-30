## A Bloom filter that learns

A *Bloom filter* says whether something is on a list. It never misses one that is, but sometimes
says yes to one that is not. A browser can keep one of dangerous web addresses. The paper puts a
small network in front, which says yes to what looks like phishing. Only the addresses that it lets
through wrongly go into a filter, which can then be smaller.

The network reads an address letter by letter. It has 6,465 numbers, as many as the paper's
smallest, and is written out here, so that PyTorch need not be downloaded for it.
