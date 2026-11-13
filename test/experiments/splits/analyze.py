#!/usr/bin/env python3
"""Compares the configurations of splits.cpp per case (shape, q, m).

old corners  the variants of the dissertation: split P x 1 or 1 x P with slices or the largest
             subtensors in case 8, one call with all threads in cases 6 and 7
inner        best split with P_loop and P_blas both above 1
middle r     best number of fused modes strictly between slices and the largest subtensors
oracle       best configuration overall

Usage: analyze.py result.csv
"""
import csv
import math
import sys
from collections import defaultdict


def load(path):
    with open(path) as f:
        rows = [r for r in csv.DictReader(line for line in f if not line.startswith('#'))]
    for r in rows:
        for k in ('p', 'q', 'fused', 'm', 'calls', 'loop', 'blas', 'chunks'):
            r[k] = int(r[k])
        r['gflops'] = float(r['gflops'])
        r['spread'] = (float(r['max_ms']) - float(r['min_ms'])) / float(r['median_ms'])
    return rows


def best(rows):
    return max(rows, key=lambda r: r['gflops']) if rows else None


def label(r):
    if r is None:
        return '-'
    fused = f" r{r['fused']}" if r['case'] == '8' else (f" c{r['chunks']}" if r['case'] == '6/7' else '')
    return f"{r['loop']}x{r['blas']}{fused}"


def main(path):
    rows = load(path)
    cores = max(r['loop'] * r['blas'] for r in rows)
    groups = defaultdict(list)
    for r in rows:
        groups[(r['shape'], r['q'], r['m'], r['case'])].append(r)

    print(f"| shape | q | m | case | calls | old corners | inner | middle r | oracle | oracle / old |")
    print(f"|---|---|---|---|---|---|---|---|---|---|")
    gains = defaultdict(list)
    winners = defaultdict(int)
    for (shape, q, m, case), g in sorted(groups.items()):
        corner = lambda r: r['loop'] == cores or r['blas'] == cores
        if case == '8':
            fmax = max(r['fused'] for r in g)
            old = best([r for r in g if corner(r) and r['fused'] in (1, fmax)])
            middle = best([r for r in g if 1 < r['fused'] < fmax])
        elif case == '6/7':
            old = best([r for r in g if r['loop'] == 1])
            middle = None
        else:
            old = best([r for r in g if corner(r)])
            middle = None
        inner = best([r for r in g if not corner(r)])
        oracle = best(g)
        gain = oracle['gflops'] / old['gflops']
        gains[case].append(gain)
        if gain > 1.02:
            kind = ('chunks' if case == '6/7' and oracle['chunks'] > 1 else
                    'inner+middle r' if not corner(oracle) and middle is not None and oracle is middle else
                    'inner' if not corner(oracle) else
                    'middle r' if case == '8' and 1 < oracle['fused'] < max(r['fused'] for r in g) else 'other')
            winners[kind] += 1
        fmt = lambda r: '-' if r is None else f"{label(r)}: {r['gflops']:.0f}"
        print(f"| {shape} | {q} | {m} | {case} | {oracle['calls']} | {fmt(old)} | {fmt(inner)} | {fmt(middle)} | {fmt(oracle)} | {gain:.2f} |")

    print()
    print("| case | cases | geo-mean oracle / old | max | cases with gain > 2 % |")
    print("|---|---|---|---|---|")
    for case, g in sorted(gains.items()):
        geo = math.exp(sum(math.log(x) for x in g) / len(g))
        print(f"| {case} | {len(g)} | {geo:.3f} | {max(g):.2f} | {sum(x > 1.02 for x in g)} |")
    print()
    print("Winners where the oracle gains more than 2 %:", dict(winners))
    spread = sorted(r['spread'] for r in rows)
    print(f"Spread (max-min)/median: median {spread[len(spread)//2]:.3f}, 90 % {spread[int(0.9*len(spread))]:.3f}")


if __name__ == '__main__':
    main(sys.argv[1])
