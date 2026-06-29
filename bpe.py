# Naive implementation of BPE for check
from collections import defaultdict
from tqdm import tqdm
import argparse
import json

def findFrequentPair(data):
    counter = defaultdict(lambda :0)

    for line in data:
        for i in range(len(line)-1):
            pair = tuple(line[i: i+2])
            counter[pair] += 1

    pair, freq = sorted(counter.items(), key=lambda x:x[1], reverse=True)[0]
    
    return pair, freq

def replaceSublist(lst, src, dst):
    result = []
    i = 0
    n = len(src)

    while i < len(lst):
        if lst[i:i+n] == src:
            result.extend(dst)
            i += n
        else:
            result.append(lst[i])
            i += 1

    return result
    
def mergePair(data, pair):
    pair = list(pair)
    pairStr = [''.join(pair)]
    totalTokenNum = 0
    
    for i in range(len(data)):
        line = data[i]
        neoLine = replaceSublist(line, pair, pairStr)
        data[i] = neoLine
        totalTokenNum += len(neoLine)

    return data, totalTokenNum

def processBPEStep(data):    
    pair, freq = findFrequentPair(data)
    data, totalTokenNum = mergePair(data, pair)
    
    return data, pair, totalTokenNum

def bpeMergeUpToVocabSize(data, targetVocabSize):
    # data = [['a', 'b', 'cd', 'efg'], ['hi', 'j']] ...
    vocab = set(atom for line in data for atom in line)
    assert len(vocab) < targetVocabSize, len(vocab)+' is larger than '+ targetVocabSize

    mergeHistory = []
    tokenNumHistory = []

    numSteps = targetVocabSize - len(vocab)

    for step in tqdm(range(numSteps)):
        data, pair, totalTokenNum = processBPEStep(data)
        mergeHistory.append(pair)
        tokenNumHistory.append(totalTokenNum)
        vocab.add(''.join(pair))

    return data, vocab, mergeHistory, tokenNumHistory

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data')
    parser.add_argument('--targetVocabSize', type=int, required=True)
    parser.add_argument('--codebook', default=None)
    args = parser.parse_args()
    
    data = [list(line.strip()) for line in open(args.data)]

    if args.codebook is not None:
        cb = json.load(open(args.codebook))
        data = [[atom for c in line for atom in cb[c]] for line in data]

    data, vocab, mergeHistory, tokenNumHistory = bpeMergeUpToVocabSize(data, args.targetVocabSize)

    print('Tokenization Example:')
    print(data[0])

    print('Final Vocab Size:', len(vocab))
    print('Token Num History:')
    print('VocabSize\tnumTokens')
    for i, nt in enumerate(tokenNumHistory):
        vocabSize = args.targetVocabSize - len(tokenNumHistory) + i + 1
        if i==0 or vocabSize%10==0 or i==len(tokenNumHistory)-1:
            print('%s\t%s'%(str(vocabSize).rjust(9), str(nt).rjust(9)))

if __name__ == '__main__':
    main()