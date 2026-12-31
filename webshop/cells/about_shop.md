## The shop

The authors copied 1,181,430 products from Amazon: title, description, bullet points, prices and
choices such as color and size. The file has 5.5 GB. It is downloaded once and read in pieces.

Their search engine is Lucene, the one inside many real shops. It ranks by BM25: a word counts for
more when few products have it, and for less in a long text. Here it is again in NumPy, with the
same way to cut words and the same settings. Only the words that somebody will search for are
indexed, which keeps it to about four gigabytes of memory.
