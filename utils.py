from string import ascii_letters

def encodeSequence(seq, char2id):
    # char sequence to id sequence
    return [char2id[c] for c in seq]

def expandByDigits(ids, nDigits):
    # repeat each character nDigits times
    out = []
    for x in ids:
        out.extend([x]*nDigits)
    return out

def lettersForDigits(nDigits):
    # digit labels. if nDigits>52 (out of a-Z), fallback to number-.
    if nDigits <= len(ascii_letters):
        return list(ascii_letters[:nDigits])
    return [str(i)+'-' for i in range(nDigits)]

def buildVocab(corpus):
    # character -> id dictionary
    vocab = {}
    for seq in corpus:
        for ch in seq:
            if ch not in vocab:
                vocab[ch] = len(vocab)
    return vocab