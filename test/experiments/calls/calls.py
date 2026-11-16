#!/usr/bin/env python3
"""Puts the variants of calls.cpp side by side.

Per probe, shape and T it prints the µs per call of every variant as one Markdown table per sequence.
For gemm it adds a table of the extra cost per call over T = 1 of the same variant.

Usage: calls.py calls-*.csv
"""
import csv
import sys
from collections import defaultdict


def load(path):
    rows = [r for r in csv.DictReader(l for l in open(path) if not l.startswith(('#', 'time=')))]
    return {(r['probe'], r['m'], r['k'], r['n'], int(r['threads']), r['sequence']): float(r['median_us']) for r in rows}


def main(paths):
    runs = {p.split('/')[-1].removeprefix('calls-').removesuffix('.csv'): load(p) for p in paths}
    names = list(runs)
    keys = sorted({k for r in runs.values() for k in r}, key=lambda k: (k[0] != 'fork', int(k[1]), int(k[2]), k[4]))
    for seq in ('back_to_back', 'after_flush'):
        print(f"\n## µs per call, {seq}\n")
        print('| probe | M x K x N | T | ' + ' | '.join(names) + ' |')
        print('|---|---|---|' + '---|' * len(names))
        for k in keys:
            if k[5] != seq:
                continue
            shape = '-' if k[0] == 'fork' else f'{k[1]} x {k[2]} x {k[3]}'
            print(f'| {k[0]} | {shape} | {k[4]} | ' + ' | '.join(f"{runs[n].get(k, float('nan')):.1f}" for n in names) + ' |')
    print("\n## gemm, extra µs per call over T = 1, back_to_back\n")
    print('| M x K x N | T | ' + ' | '.join(names) + ' |')
    print('|---|---|' + '---|' * len(names))
    for k in keys:
        if k[0] != 'gemm' or k[5] != 'back_to_back' or k[4] == 1:
            continue
        one = k[:4] + (1, k[5])
        print(f'| {k[1]} x {k[2]} x {k[3]} | {k[4]} | ' + ' | '.join(f"{runs[n][k] - runs[n][one]:+.1f}" for n in names) + ' |')


if __name__ == '__main__':
    main(sys.argv[1:])
