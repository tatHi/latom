import argparse
import json
import sys

def splitEncodedLine(line, boundaryPrefix):
    assert line.startswith(boundaryPrefix), f'This line does not start with {boundaryPrefix}: {line}'
    neoLine = [boundaryPrefix+sub for sub in line.split(boundaryPrefix)[1:]]
    return neoLine
    
def getReversedCodebook(codebook):
    cb = {''.join(v):k for k, v in codebook.items()}
    return cb

def decode(line, codebook, boundaryPrefix):
    decodedLine = [codebook[sub] for sub in splitEncodedLine(line, boundaryPrefix)]
    return decodedLine

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default=None)
    parser.add_argument('--codebook')
    args = parser.parse_args()

    codebook = json.load(open(args.codebook))
    codebook = getReversedCodebook(codebook)
    boundaryPrefix = None
    
    if args.data:
        for line in open(args.data):
            line = line.strip()
            if boundaryPrefix is None:
                boundaryPrefix = line[0] # The first letter must be the prefix to identify character boundary
                
            decodedLine = decode(line, codebook, boundaryPrefix)
            print(''.join(decodedLine))
    else:
        while True:
            line = sys.stdin.readline().strip()
            if not line:
                break
            if boundaryPrefix is None:
                boundaryPrefix = line[0] # The first letter must be the prefix to identify character boundary

            decodedLine = decode(line, codebook, boundaryPrefix)
            print(''.join(decodedLine))

if __name__=='__main__':
    main()