import random
import numpy as np
from collections import defaultdict
from pomegranate.hmm import DenseHMM, SparseHMM
from pomegranate.distributions import Categorical
import torch
from utils import lettersForDigits, encodeSequence, expandByDigits, buildVocab
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def buildCyclicHmm(nDigits,
                   statesPerDigit,
                   vocabSize,
                   seed,
                   useDense=False):
    
    # Constructing HMM with nDigits blocks (each block composed of K=statesPerDigit states).
    # This HMM only allows the transition from block i to block (i+1)%nDigits.
    # starts: uniform of block 0, ends: uniform of block(ndigits-1)
    # returns: (model, blockLetters)

    assert nDigits >= 1 and statesPerDigit >= 1
    assert vocabSize > 0
    random.seed(seed); np.random.seed(seed)

    blockLetters = lettersForDigits(nDigits)
    K = statesPerDigit
    S = nDigits * statesPerDigit

    # Initializing emission distribution (categorical)
    def randUniformProbs(n):
        w = np.ones(n) + np.random.rand(n)*1e-3
        w /= w.sum()
        return w

    dists = []
    for _b in range(nDigits):
        for _k in range(statesPerDigit):
            p = randUniformProbs(vocabSize)
            d = Categorical([p], pseudocount=1e-2, inertia=0.1)
            dists.append(d)

    # starts: uniform only for block0 
    starts = [0.0]*S
    for idx in range(0, statesPerDigit):
        starts[idx] = 1.0 / statesPerDigit

    # edges: only block i -> block (i+1)%nDigits (hard zero mask)
    def blockRange(bIdx):
        start = bIdx * statesPerDigit
        end = start + statesPerDigit
        return range(start, end)

    # ends: only the final block can transit to the end state
    ends = [0.0]*S
    for idx in blockRange(nDigits-1):
        ends[idx] = 1.0 / statesPerDigit

    if useDense:
        # DenseHMM: pass (S,S) matrix
        A = np.zeros((S, S), dtype=np.float32)
        for i in range(nDigits):
            j = (i + 1) % nDigits
            for s in blockRange(i):
                A[s, j*K:(j+1)*K] = 1.0 / K  # uniform for the allowed transition
        model = DenseHMM(
            dists,
            edges=A,
            starts=np.asarray(starts, dtype=np.float32),
            ends=np.asarray(ends, dtype=np.float32),
            verbose=False
        ).to(DEVICE)
    else:
        # SparseHMM: pass triplet
        edges = []
        for i in range(nDigits):
            j = (i + 1) % nDigits
            for s in blockRange(i):
                for t in blockRange(j):
                    edges.append([dists[s], dists[t], 1.0 / K])
        model = SparseHMM(
            dists, edges=edges, starts=starts, ends=ends, verbose=False
        ).to(DEVICE)

    # embed meta information
    model._nDigits = nDigits
    model._statesPerDigit = statesPerDigit
    model._blockLetters = blockLetters
    return model, blockLetters

def fitHmm(model,
           expandedSequence,
           maxIters=12,
           stopThreshold=1e-3,
           verbose=False):
    # expandedSequence: Sequence of ids whose elements are repeated N times
    X = [torch.as_tensor(np.asarray(seq, np.int64).reshape(-1,1), device=DEVICE) 
         for seq in expandedSequence]
    model.max_iter = maxIters
    model.stop_threshold = stopThreshold
    model.verbose = verbose
    model.fit(X)

def predictPosteriorsBatch(model, expandedSequence):
    # expandedSequence: Sequence of ids whose elements are repeated N times
    # return: posterior for each (Lexp, S), preserving the input order

    # 1) Grouping by length
    buckets = defaultdict(list)  # length -> list of (idx, seq)
    for idx, seq in enumerate(expandedSequence):
        buckets[len(seq)].append((idx, seq))

    # 2) Output buffer
    results = [None] * len(expandedSequence)

    # 3) Processing each bucket with the same-length batch
    for L, items in buckets.items():
        # int64 tensor of (batch, L, 1)
        B = len(items)
        # (B,L,1) on GPU
        X = torch.empty((B, L, 1), dtype=torch.int64, device=DEVICE)
        for b, (_, seq) in enumerate(items):
            X[b, :, 0] = torch.as_tensor(seq, dtype=torch.int64, device=DEVICE)
            
        # 4) predict_proba at once
        posts = model.predict_proba(X)                 # (B,L,S) torch on DEVICE
        posts = torch.nan_to_num(posts, nan=0.0)       # for safety
        posts = posts / posts.sum(dim=2, keepdim=True).clamp_min(1e-12)

        arr = posts.detach().cpu().numpy()             # to cpu
        for b, (orig_idx, _) in enumerate(items):
            results[orig_idx] = arr[b]

    return results

# Probability that each code appears at each digit: averaging over all appearances
def computeCharDigitProbsFast(model, corpus, char2id, nDigits=None, statesPerDigit=None, batchSize=256):
    if nDigits is None: nDigits = getattr(model, "_nDigits")
    if statesPerDigit is None: statesPerDigit = getattr(model, "_statesPerDigit")
    C = len(char2id); N = nDigits; K = statesPerDigit

    idsList  = [np.asarray([char2id[c] for c in seq], dtype=np.int64) for seq in corpus]
    expanded = [np.repeat(ids, N).astype(np.int64) for ids in idsList]

    mass   = np.zeros((C, N, K), dtype=np.float64)
    counts = np.zeros((C, N),    dtype=np.int64)

    batchPosts = predictPosteriorsBatch(model, expanded)  # List[(Lexp,S)]

    for idx, post in enumerate(batchPosts):
        ids = idsList[idx]                     # (L,)
        Lexp, S = post.shape                   # S should be N*K
        assert S == N*K, f"S={S} but N*K={N*K}"
        assert Lexp % N == 0, f"Lexp={Lexp} not divisible by N={N}"
        L = Lexp // N

        # Reshape (Lexp, S) -> (L, N, S), where N corresponds to the cyclic phase.
        # For phase p, extract the states in block p (p*K:(p+1)*K).
        postLNS = post.reshape(L, N, S)        # (L, N, N*K)

        for p in range(N):
            # (L, K) posterior matrix for phase p
            probsLK = postLNS[:, p, p*K:(p+1)*K]  # (L, K)
            # Accumulate posterior mass for each char id
            np.add.at(mass[:, p, :], ids, probsLK)
            np.add.at(counts[:, p],   ids, 1)

    probs = mass / np.maximum(counts[..., None], 1e-12)
    probs /= np.maximum(probs.sum(axis=2, keepdims=True), 1e-12)
    return probs  # (C, N, K)

def trainHMM(corpus,
              nDigits=3,
              statesPerDigit=5,
              seed=0,
              maxIters=10,
              verbose=True,
              useDense=False):
    
    char2id = buildVocab(corpus)
    model, letters = buildCyclicHmm(nDigits=nDigits,
                                    statesPerDigit=statesPerDigit,
                                    vocabSize=len(char2id),
                                    seed=seed,
                                    useDense=useDense)
    expanded = [expandByDigits(encodeSequence(seq, char2id), nDigits) for seq in corpus]
    fitHmm(model, expanded, maxIters=maxIters, stopThreshold=1e-3, verbose=verbose)
    return model, char2id
