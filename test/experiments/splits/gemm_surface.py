#!/usr/bin/env python3
"""Summarises the cold gemm surface of gemm.cpp.

For every shape M x K x N: the best number of threads T* and its speedup over one thread.
Tables of T* over M and N for each K show where more BLAS threads stop helping.
With two files (libomp and libgomp) it compares the runtimes per shape and thread count.

Usage: gemm_surface.py gemm-libomp.csv [gemm-libgomp.csv]
"""
import csv
import math
import sys
from collections import defaultdict


def load(path):
    rows = [r for r in csv.DictReader(l for l in open(path) if not l.startswith('#'))]
    data = {}
    for r in rows:
        data[(int(r['m']), int(r['k']), int(r['n']), int(r['threads']))] = float(r['gflops'])
    return data


def best_threads(data):
    shapes = defaultdict(dict)
    for (m, k, n, t), g in data.items():
        shapes[(m, k, n)][t] = g
    out = {}
    for s, by_t in shapes.items():
        # the smallest thread count within 5 % of the best one
        top = max(by_t.values())
        t_star = min(t for t, g in by_t.items() if g >= 0.95 * top)
        out[s] = (t_star, by_t[t_star] / by_t[1], top)
    return out


def main(paths):
    data = load(paths[0])
    best = best_threads(data)
    P = max(t for *_, t in data)
    print(f"Shapes: {len(best)}, threads 1 .. {P}")
    for k in sorted({s[1] for s in best}):
        ms = sorted({s[0] for s in best if s[1] == k})
        ns = sorted({s[2] for s in best if s[1] == k})
        print(f"\nK = {k}: T* (threads within 5 % of the best), M down, N across")
        print("| M \\ N | " + " | ".join(map(str, ns)) + " |")
        print("|---|" + "---|" * len(ns))
        for m in ms:
            cells = [f"{best[(m, k, n)][0]}" if (m, k, n) in best else "-" for n in ns]
            print(f"| {m} | " + " | ".join(cells) + " |")
    full = [v for v in best.values()]
    print(f"\nShapes whose best is below {P} threads: {sum(t < P for t, _, _ in full)} of {len(full)}")
    print(f"Shapes whose best is at most {P//4} threads: {sum(t <= P//4 for t, _, _ in full)} of {len(full)}")

    if len(paths) > 1:
        other = load(paths[1])
        common = [key for key in data if key in other]
        ratios = [data[key] / other[key] for key in common]
        geo = math.exp(sum(map(math.log, ratios)) / len(ratios))
        far = [key for key, r in zip(common, ratios) if abs(math.log(r)) > math.log(1.2)]
        print(f"\n{paths[0].split('/')[-1]} / {paths[1].split('/')[-1]}: {len(common)} measurements, "
              f"geo-mean {geo:.3f}, more than 20 % apart: {len(far)}")
        big = [key for key in common if 2*key[0]*key[1]*key[2] >= 1e6]
        if big:
            rb = [data[key] / other[key] for key in big]
            print(f"  calls with at least 1 MFLOP: {len(big)}, geo-mean {math.exp(sum(map(math.log, rb)) / len(rb)):.3f}")


if __name__ == '__main__':
    main(sys.argv[1:])
