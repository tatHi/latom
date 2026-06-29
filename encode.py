import argparse
import json
import sys

def encode(line, codebook):
    encodedLine = [atom for c in line for atom in codebook[c]]
    return encodedLine

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default=None)
    parser.add_argument('--codebook')
    args = parser.parse_args()

    codebook = json.load(open(args.codebook))

    if args.data:
        for line in open(args.data):
            line = line.strip()
            encodedLine = encode(line, codebook)
            print(''.join(encodedLine))
    else:
        while True:
            line = sys.stdin.readline().strip()
            if not line:
                break
            encodedLine = encode(line, codebook)
            print(''.join(encodedLine))

if __name__=='__main__':
    main()