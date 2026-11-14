#!/usr/bin/env python3
"""What the whole configuration space gains over a single method, per tensor constellation.

A constellation describes what the plan sees, not the tensor:
  case 8     how the calls compare with the cores P: L with slices (r = 1) and with the largest subtensors
             (largest r), and the total work
  case 6/7   m = 1 (one gemv-like gemm) or m > 1, and the total work
Per constellation it reports the geo-mean speedup of the oracle (best measured configuration) over
  par-loop     P x 1 with slices, or chunks P x 1 in cases 6/7
  par-blas     1 x P with the largest subtensors, one call in cases 6/7
  combined     the heuristic of the dissertation, which picks one of the corners
  best corner  the faster of all corners P x 1 and 1 x P with any r, as if one knew which method to take
and the largest speedup over the best corner. The gain over the best corner splits into two levers:
  splits       the best configuration with all P threads (inner splits P_loop x P_blas, chunks) over the best corner
  threads      the oracle over the best configuration with all P threads, i.e. what fewer threads T < P add
The last column weights by time: the summed time of the best corners over the summed time of the oracles.

Usage: constellation.py result.csv [min_m]
min_m = 2 leaves out m = 1, which is a ttv with a mode of length 1.
"""
import math
import sys
from collections import defaultdict

from rule import load, lookup, dissertation, always_loop, always_blas


def geo(xs):
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float('nan')


def work_class(w):
    return 'small < 0.1 GFLOP' if w < 1e8 else 'medium 0.1-10 GFLOP' if w < 1e10 else 'large > 10 GFLOP'


def constellation(pr, P):
    if pr['case'] != '8':
        return ('6/7', 'm = 1' if pr['m'] == 1 else 'm > 1')
    l_slices = pr['r'][min(pr['r'])][0]
    l_sub = pr['r'][max(pr['r'])][0]
    if l_sub >= P:
        calls = 'L >= P even with the largest subtensors'
    elif l_slices >= P:
        calls = 'L >= P only with slices'
    else:
        calls = 'L < P even with slices'
    return ('8', calls)


def best_corner(pr, P):
    corners = [t for (r, loop, blas, chunks), t in pr['cfg'].items() if loop * blas == P and (loop == 1 or blas == 1)]
    return min(corners) if corners else None


def main(path, min_m=1):
    probs, P = load(path)
    probs = {k: pr for k, pr in probs.items() if pr['m'] >= min_m}
    rows = defaultdict(lambda: defaultdict(list))
    for pr in probs.values():
        oracle = min(pr['all'])
        key = constellation(pr, P) + (work_class(2 * pr['size'] * pr['m']),)
        row = rows[key]
        row['n'].append(1)
        for name, choose in (('par-loop', always_loop), ('par-blas', always_blas), ('combined', dissertation)):
            t = lookup(pr, choose(pr, P), P)
            if t is not None:
                row[name].append(t / oracle)
        t = best_corner(pr, P)
        if t is not None:
            row['corner'].append(t / oracle)
            full = min(v for (r, loop, blas, chunks), v in pr['cfg'].items() if loop * blas == P)
            row['splits'].append(t / full)
            row['threads'].append(full / oracle)
            row['t_corner'].append(t)
            row['t_oracle'].append(oracle)

    order = ['L >= P even with the largest subtensors', 'L >= P only with slices', 'L < P even with slices', 'm = 1', 'm > 1']
    works = ['small < 0.1 GFLOP', 'medium 0.1-10 GFLOP', 'large > 10 GFLOP']
    print(f"{path.split('/')[-1]}: P = {P}, {len(probs)} problems; speedup of the oracle over each method (geo-mean)\n")
    print("| case | calls / rank | work | problems | over par-loop | over par-blas | over combined | over best corner "
          "| = splits | x threads | max over best corner | time-weighted over best corner |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    fmt = lambda xs: f"{geo(xs):.2f}" if xs else "-"
    for c in order:
        for w in works:
            for key in [k for k in rows if k[1] == c and k[2] == w]:
                r = rows[key]
                print(f"| {key[0]} | {c} | {w} | {len(r['n'])} | {fmt(r['par-loop'])} | {fmt(r['par-blas'])} | "
                      f"{fmt(r['combined'])} | {fmt(r['corner'])} | {fmt(r['splits'])} | {fmt(r['threads'])} | "
                      f"{max(r['corner']):.2f} | {sum(r['t_corner']) / sum(r['t_oracle']):.2f} |")
    allr = defaultdict(list)
    for r in rows.values():
        for k, v in r.items():
            allr[k] += v
    print(f"| all | | | {len(allr['n'])} | {fmt(allr['par-loop'])} | {fmt(allr['par-blas'])} | {fmt(allr['combined'])} | "
          f"{fmt(allr['corner'])} | {fmt(allr['splits'])} | {fmt(allr['threads'])} | {max(allr['corner']):.2f} | "
          f"{sum(allr['t_corner']) / sum(allr['t_oracle']):.2f} |")


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1)
