"""Map word-level BIO labels to subtoken positions."""

def align_labels(word_labels, word_ids, label2id):
    result = []
    previous = None
    for word_id in word_ids:
        if word_id is None:
            result.append(-100)
        elif word_id != previous:
            result.append(label2id[word_labels[word_id]])
        else:
            result.append(-100)
        previous = word_id
    return result


def first_subtoken_positions(word_ids):
    positions = []
    previous = None
    for index, word_id in enumerate(word_ids):
        if word_id is not None and word_id != previous:
            positions.append(index)
        previous = word_id
    return positions
