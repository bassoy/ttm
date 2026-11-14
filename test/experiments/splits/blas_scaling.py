#!/usr/bin/env python3
"""Explains the gain of the configuration space by how well BLAS scales the gemm of a problem.

For every problem it looks up the gemm of the par-blas corner (rows of the largest subtensor x K x m in
case 8, the one gemm in cases 6/7) in the measured gemm surface of gemm.cpp, at the nearest grid point in
log2(M), log2(K), log2(N), and takes the BLAS speedup t(1 thread) / t(P threads).
It reports the gain of the oracle over par-blas by that speedup, and the gain over the better corner
by that speedup and by whether the calls fill the cores.

Usage: blas_scaling.py result.csv gemm-surface.csv [min_m]
"""
import csv
import math
import sys
from collections import defaultdict

from rule import load, lookup, always_blas
from constellation import best_corner, geo


def surface(path):
    times = {}
    for r in csv.DictReader(l for l in open(path) if not l.startswith('#')):
        times[(int(r['m']), int(r['k']), int(r['n']), int(r['threads']))] = float(r['median_ms'])
    return times


def speedup(times, P, M, K, N):
    lg = lambda x: math.log2(max(1, x))
    grid = {k[:3] for k in times if k[3] == P and k[:3] + (1,) in times}
    g = min(grid, key=lambda p: (lg(p[0]) - lg(M))**2 + (lg(p[1]) - lg(K))**2 + (lg(p[2]) - lg(N))**2)
    return times[g + (1,)] / times[g + (P,)]


def spearman(x, y):
    rank = lambda v: {i: r for r, i in enumerate(sorted(range(len(v)), key=lambda i: v[i]))}
    rx, ry, n = rank(x), rank(y), len(x)
    mx, my = sum(rx.values()) / n, sum(ry.values()) / n
    cov = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    return cov / math.sqrt(sum((rx[i] - mx)**2 for i in range(n)) * sum((ry[i] - my)**2 for i in range(n)))


def main(path, gemm_path, min_m=1):
    probs, P = load(path)
    times = surface(gemm_path)
    by_s, cross = defaultdict(list), defaultdict(list)
    s_all, gain_blas = [], []
    for pr in probs.values():
        if pr['m'] < min_m:
            continue
        if pr['case'] == '8':
            L, M = pr['r'][max(pr['r'])]
            L_most = pr['r'][min(pr['r'])][0]
        else:
            M, L = pr['size'] // pr['k'], 1
            L_most = M if pr['m'] == 1 else 1
        s = speedup(times, P, M, pr['k'], pr['m'])
        oracle = min(pr['all'])
        b, c = lookup(pr, always_blas(pr, P), P), best_corner(pr, P)
        if b is None or c is None:
            continue
        sc = '< 2' if s < 2 else '2-8' if s < 8 else '8-16' if s < 16 else '>= 16'
        by_s[sc].append(b / oracle)
        s_all.append(s); gain_blas.append(b / oracle)
        sc3 = 'poor (< 4)' if s < 4 else 'medium (4-16)' if s < 16 else 'good (>= 16)'
        lc = 'L >= P' if L >= P else 'L >= P only with slices' if L_most >= P else 'L < P'
        cross[(sc3, lc)].append(c / oracle)

    print(f"{path.split('/')[-1]}, gemm surface {gemm_path.split('/')[-1]}, P = {P}, m >= {min_m}\n")
    print(f"| BLAS speedup with {P} threads | problems | oracle over par-blas |")
    print("|---|---|---|")
    for sc in ['< 2', '2-8', '8-16', '>= 16']:
        print(f"| {sc} | {len(by_s[sc])} | {geo(by_s[sc]):.2f} |")
    print(f"\nSpearman rank correlation of BLAS speedup and gain over par-blas: {spearman(s_all, gain_blas):.2f} ({len(s_all)} problems)\n")
    cols = ['L >= P', 'L >= P only with slices', 'L < P']
    print("Oracle over the better corner (problems)\n")
    print("| BLAS speedup \\ calls | " + " | ".join(cols) + " |")
    print("|---|---|---|---|")
    for sc in ['poor (< 4)', 'medium (4-16)', 'good (>= 16)']:
        print(f"| {sc} | " + " | ".join(f"{geo(cross[(sc, l)]):.2f} ({len(cross[(sc, l)])})" if cross[(sc, l)] else "-" for l in cols) + " |")


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1)
