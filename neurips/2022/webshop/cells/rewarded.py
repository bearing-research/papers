# @name The shopper that also learned from rewards
# @fetch rewarded_file https://huggingface.co/webshop/il-rl-choice-bert-image_1/resolve/1a0f94f9ca9a153dc67b5ad617298fead3f60f67/pytorch_model.bin
# @fetch bert_words https://huggingface.co/google-bert/bert-base-uncased/resolve/86b5e0934494bd15c9632b12f734a8a67f723594/tokenizer.json
# @timeout 7200
from functools import partial

rewarded = send(partial(trained, chooser=Chooser(rewarded_file, bert_words)), offered=five)
summary(rewarded).round(1).to_frame("trained, then rewarded")
