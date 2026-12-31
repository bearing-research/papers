# @name The trained shopper in a smaller shop
# @fetch taught_file https://huggingface.co/webshop/il-choice-bert-image_1/resolve/7051b8bd6e7aca03dac467e2cef998f104034d83/pytorch_model.bin
# @fetch bert_words https://huggingface.co/google-bert/bert-base-uncased/resolve/86b5e0934494bd15c9632b12f734a8a67f723594/tokenizer.json
# @timeout 7200
from functools import partial

small = send(partial(trained, chooser=Chooser(taught_file, bert_words)), "1,000", five)
summary(small).round(1).to_frame("trained, 1,000 products")
