# @name Find the phrases
# @fetch asked_phrases https://raw.githubusercontent.com/tmikolov/word2vec/master/questions-phrases.txt
@njit
def joined(row, pairs, new, size):
    """Put one number in place of two words that form a phrase, from left to right."""
    out, end, at = np.empty(len(row), np.int32), 0, 0
    while at < len(row):
        out[end] = row[at]
        if at + 1 < len(row) and row[at] >= 0 and row[at + 1] >= 0:
            key = np.int64(row[at]) * size + row[at + 1]
            where = np.searchsorted(pairs, key)
            if where < len(pairs) and pairs[where] == key:
                out[end] = new + where
                at += 1
        end += 1
        at += 1
    return out[:end]


def with_phrases(text, least):
    """Two words are a phrase if they come together far more often than their counts suggest."""
    row, size = text.row, np.int64(len(text.words))
    together = (row[:-1] >= 0) & (row[1:] >= 0)
    keys = np.sort(row[:-1][together] * size + row[1:][together])
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    pairs, many = keys[starts], np.diff(np.r_[starts, len(keys)])
    one, other = pairs // size, pairs % size
    score = (many - RARE) / (text.counts[one] * text.counts[other]) * text.counts.sum()
    pairs = pairs[score > least]
    names = np.char.add(np.char.add(text.words[pairs // size], "_"), text.words[pairs % size])
    return renumbered(joined(row, pairs, size, size), np.concatenate([text.words, names]))


# Twice, the second time with a lower bar, so that phrases of three and four words are found too.
texts = {"with phrases": with_phrases(with_phrases(plain, 200), 100)}
with_them = texts["with phrases"].words
asked_too, _ = questions(asked_phrases, texts["with phrases"])
has = np.char.find(with_them, "_") >= 0
print(
    f"{has.sum():,} of {len(has):,} are phrases, {len(asked_too):,} of 3,218 questions can be asked"
)
pd.Series(with_them[has][:12]).to_frame("the most frequent")
