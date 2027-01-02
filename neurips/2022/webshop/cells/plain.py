# @name The same, typing the instruction as it is
# @fetch taught_file https://huggingface.co/webshop/il-choice-bert-image_1/resolve/7051b8bd6e7aca03dac467e2cef998f104034d83/pytorch_model.bin
# @fetch bert_words https://huggingface.co/google-bert/bert-base-uncased/resolve/86b5e0934494bd15c9632b12f734a8a67f723594/tokenizer.json
# @timeout 7200
from functools import partial

alone = [[text] for text in instructions]
plainly = send(partial(trained, chooser=Chooser(taught_file, bert_words)), offered=alone)
summary(plainly).round(1).to_frame("trained, types the instruction")
