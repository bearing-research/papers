# @name Questions with one right answer
# @fetch asked_words https://raw.githubusercontent.com/tmikolov/word2vec/master/questions-words.txt
def questions(file, text):
    """The authors' questions, such as *Athens is to Greece as Baghdad is to what?*, where all four
    words are known. Grammar, such as *amazing, amazingly*, is kept apart from the rest."""
    number = {word: n for n, word in enumerate(text.words)}
    rows, kinds, kind = [], [], ""
    for line in file.read_text().lower().splitlines():
        if line.startswith(":"):
            kind = line[2:]
        elif all(word in number for word in line.split()):
            rows.append([number[word] for word in line.split()])
            kinds.append(kind)
    return np.array(rows), np.array(kinds)


def answers(vectors, asked, only_third=False):
    """Which are answered right: b - a + c, and the nearest word that is not one of the three."""
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    right = []
    for some in np.array_split(asked, max(1, len(asked) // 500)):
        a, b, c, d = some.T
        close = (unit[c] if only_third else unit[b] - unit[a] + unit[c]) @ unit.T
        for one in (a, b, c):
            close[np.arange(len(some)), one] = -np.inf
        right.append(close.argmax(axis=1) == d)
    return np.concatenate(right)


asked, kinds = questions(asked_words, plain)
grammar = np.char.startswith(kinds, "gram")
print(f"{len(asked):,} questions, {grammar.sum():,} of them on grammar")
