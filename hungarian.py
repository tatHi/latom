import numpy as np
from itertools import product
from scipy.optimize import linear_sum_assignment

def buildAllCombos(statesPerDigit, nDigits):
    # (K^N, N): each row is a combination of code index 0 ... K-1
    combos = np.array(list(product(range(statesPerDigit), repeat=nDigits)), dtype=np.int64)
    return combos

def buildScoreMatrixFromProbs(charDigitProbs,
                              digitWeights=None):
    # charDigitProbs: (C, N, K)
    # returns: (score(C, K^N), combos(K^N, N))

    C, N, K = charDigitProbs.shape
    combos = buildAllCombos(K, N)  # (M, N) with M=K^N
    M = combos.shape[0]

    if digitWeights is None:
        digitWeights = np.ones(N, dtype=np.float64)
    else:
        digitWeights = np.asarray(digitWeights, dtype=np.float64)
        assert digitWeights.shape == (N,)

    score = np.zeros((C, M), dtype=np.float64)
    for p in range(N):
        selected = np.take(charDigitProbs[:, p, :], combos[:, p], axis=1)  # (C, M)
        score += np.log(digitWeights[p] * selected)
    return score, combos

def hungarianAssignCodes(scoreMatrix):
    # returns: colPerRow (C,)  column index corresponding to each character

    C, M = scoreMatrix.shape
    if M < C:
        raise ValueError(
            f"Not enough candidate codes available: M={M} < C={C}. "
            f"Increase statesPerDigit or nDigits to generate more codes."
        )
    cost = -scoreMatrix  # maximization based on scores -> minimazation based on costs
    rowInd, colInd = linear_sum_assignment(cost)
    return colInd[np.argsort(rowInd)]  

def buildCodebookFromAssignment(char2id,
                                combos,
                                colPerRow,
                                blockLetters):
    # constructing codebook from the assignment results {char: (A1, B1, ...)}
    id2char = {v: k for k, v in char2id.items()}
    N = combos.shape[1]
    codebook = {}
    for cid in range(len(id2char)):
        choice = combos[colPerRow[cid]]  # (N,)
        parts = [f"{blockLetters[p]}{choice[p]}" for p in range(N)]
        codebook[id2char[cid]] = tuple(parts)
    return codebook