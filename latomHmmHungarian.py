import os
import warnings
import numpy as np
from hmm import *
from hungarian import *

def hmmHungarian(corpus=None, nDigits=3, statesPerDigit=5, seed=42, useDense=False):
    # one-to-one mapping
    
    # very small corpus for debugging
    if corpus is None:
        corpus = [list("abaca"), list("cba"), list("aaacb")]

    # Training HMM
    print('Training HMM...')
    model, char2id = trainHMM(corpus, nDigits=nDigits, statesPerDigit=statesPerDigit, seed=seed, maxIters=8, verbose=True, useDense=useDense)

    # 1) Probabilities for char x digit. C: charVocabSize, N: codeLength, K:codeVocabSize per digit
    probs = computeCharDigitProbsFast(model, corpus, char2id)  # (C, N, K)

    # 2) Score matrix （C x K^N）
    scoreMatrix, combos = buildScoreMatrixFromProbs(probs)

    # 3) Hungarian algorithm （assignment）
    print('Hungarian Algorithm...')
    colPerRow = hungarianAssignCodes(scoreMatrix)

    # 4) Codebook
    codebook = buildCodebookFromAssignment(char2id, combos, colPerRow, model._blockLetters)

    print(f"\nHungarian-assigned codebook (N={model._nDigits}, K={model._statesPerDigit}):")
    for ch, parts in codebook.items():
        print(f"{ch} -> {'-'.join(parts)}")

    return codebook

def showCodebook(codebook, size, emptySymbol='@'):
    table = [[emptySymbol for _ in range(size)] for __ in range(size)]
    for ch, parts in codebook.items():
        a, b = parts
        a = int(a[1:])
        b = int(b[1:])
        table[a][b] = ch
    
    table = np.array(table)
    print(table)
    print(f'{emptySymbol} means the empty slot')

def randomSelectData(data, maxCharSize, charVocab=None):
    # Shuffling the data and sample lines by prioritizing the character coverage
    if charVocab is None:
        charVocab = set(c for line in data for c in line)
    
    ids = list(range(len(data)))
    random.shuffle(ids)

    selectedIds = set()
    collectedCharSet = set()

    # First sampling lines to cover as many characters as possible
    for k, i in enumerate(ids):
        line = data[i]
        lineCharSet = set(c for c in line)
        if 0 < len(lineCharSet - collectedCharSet):
            selectedIds.add(i)
            collectedCharSet |= lineCharSet

        print('\rCoverage: %.5f%%, Checked Data: %.5f%%'%(len(collectedCharSet)/len(charVocab)*100, k/len(ids)*100), end='')
        if len(charVocab - collectedCharSet) == 0:
            print('')
            break
            
    print('Num of selectedIds:', len(selectedIds))
    charSize = sum([len(data[i]) for i in selectedIds])
    print('Current Char Size: %d'%charSize)

    # then sample lines up to the specified character size
    for k, i in enumerate(ids):
        if i in selectedIds:
            continue
        line = data[i]
        lineCharSize = len(line)
        if charSize + lineCharSize <= maxCharSize:
            selectedIds.add(i)
            charSize += lineCharSize
        
        if charSize == maxCharSize:
            break
    print('')
    print('Num of selectedIds:', len(selectedIds))
    print('CharSize:', charSize)
    
    return [data[i] for i in selectedIds]
    

if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default=None, help='path to text')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--nDigits', type=int, default=2, help='N in the paper')
    parser.add_argument('--statesPerDigit', type=int, default=8, help='K in the paper')
    parser.add_argument('--output', help='path for saving the constructed codebook')
    parser.add_argument('--useDense', action='store_true')
    parser.add_argument('--maxCharSize', default=-1, type=int, help='Specify the maximum characters used in the training, -1 to use all data')
    args = parser.parse_args()

    # ---
    print('--- ARGS ---')
    print('data:', args.data)
    print('--->', 'Use all lines' if args.maxCharSize==-1 else 'Use %d chars'%args.maxCharSize)
    print('seed:', args.seed)
    print('output:', args.output)
    print('hmmType:', 'dense' if args.useDense else 'sparse')
    print('nDigits(N):', args.nDigits)
    print('statesPerDigit(K):', args.statesPerDigit)
    print('---> Codebook capacity (K^N):', args.statesPerDigit**args.nDigits)
    print('--- ---- ---')
    # ---

    if os.path.exists(args.output):
        print('FILE EXISTS:', args.output)
        exit()

    if args.data.endswith('.txt'):
        data = [line.strip() for line in open(args.data)]
    elif args.data.endswith('.jsonl'):
        data = [json.loads(line)['text'] for line in open(args.data)]
    elif args.data.endswith('.json'):
        data = json.load(open(args.data))
    else:
        print('args.data is not valid')
        exit()
    charVocab = set(c for line in data for c in line)

    # select samples
    if args.maxCharSize != -1:
        data = randomSelectData(data, args.maxCharSize, charVocab=charVocab)

    # do main proc    
    print('Start HMM-Hungarian Codebook Construction...')
    charVocabSize = len(charVocab)
    if args.statesPerDigit ** args.nDigits < charVocabSize:
        newStatesPerDigit = int(charVocabSize ** (1/args.nDigits)) + 1
        print('CharVocabSize:', charVocabSize)
        print('But capability:', args.statesPerDigit ** args.nDigits)
        print('Then change the number of states to:', newStatesPerDigit)
        setattr(args, 'statesPerDigit', newStatesPerDigit)

    codebook = hmmHungarian(corpus=data, nDigits=args.nDigits, statesPerDigit=args.statesPerDigit, 
                             seed=args.seed, useDense=args.useDense)
    
    if args.nDigits==2:
        showCodebook(codebook, size=args.statesPerDigit)
    
    json.dump(codebook, open(args.output, 'w'), ensure_ascii=False)
