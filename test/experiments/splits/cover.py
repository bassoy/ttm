#!/usr/bin/env python3
"""Selects ttm problems (shape, q, m) that cover target cells of the configuration space.

A cell describes what the plan makes of a problem, not the tensor itself:
  case 8     calls L, FLOP per gemm call, contraction length K and rank m, for every number of fused modes r
  case 6/7   total FLOP, K and m of the one gemm that chunks may split
The candidates are tensors with first-order layout and powers of two as extents, at most 2^27 elements.

  v2  dense grid: up to --per-cell problems with distinct shapes for every cell
  v3  covering set: few shapes, every cell hit at least --cover times

Usage: cover.py v2|v3 [--per-cell 3] [--cover 2] > problems.csv
The output lists name, extents (x-separated), q and m, plus a coverage report on stderr.
"""
import argparse
import itertools
import math
import sys
from collections import defaultdict

EXTENTS = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
MAX_ELEMENTS = 1 << 27
MIN_ELEMENTS = 1 << 16
RANKS = [1, 4, 16, 64, 256]


def bin_calls(L):
    return next(b for b, hi in enumerate([1, 4, 16, 64, 256, 1024, math.inf]) if L <= hi)


def bin_flop(f):
    return min(5, max(0, int(math.log10(f)) - 4))          # 1e4 .. 1e9 and above


def bin_k(k):
    return 0 if k <= 16 else 1 if k <= 128 else 2


def bin_m(m):
    return 0 if m == 1 else 1 if m <= 8 else 2 if m <= 64 else 3


def cells_of(n, q, m):
    """Cells that problem (n, q, m) reaches over all numbers of fused modes."""
    p = len(n)
    k = n[q-1]
    size = math.prod(n)
    out = set()
    if 1 < q < p:                                            # case 8 with the first-order layout
        for r in range(1, q):
            rows = math.prod(n[:r])
            calls = math.prod(n[r:q-1]) * math.prod(n[q:])
            out.add(('8', bin_calls(calls), bin_flop(2*rows*k*m), bin_k(k), bin_m(m)))
    else:                                                    # cases 6 and 7: one gemm over all other modes
        out.add(('6/7', bin_flop(2*size*m), bin_k(k), bin_m(m)))
    return out


def candidates():
    """Yields (shape, q, m, cells) for orders 3 to 5."""
    for p in (3, 4, 5):
        for n in itertools.product(EXTENTS, repeat=p):
            size = math.prod(n)
            if not MIN_ELEMENTS <= size <= MAX_ELEMENTS:
                continue
            for q in range(1, p+1):
                for m in RANKS:
                    if m > n[q-1] or size // n[q-1] * m > MAX_ELEMENTS:   # C must fit as well
                        continue
                    yield n, q, m, cells_of(n, q, m)


def name(n):
    return 'x'.join(map(str, n))


def dense(per_cell):
    """Up to per_cell problems with distinct shapes for every cell, preferring small tensors."""
    chosen = {}
    shapes_in = defaultdict(set)
    for n, q, m, cells in sorted(candidates(), key=lambda c: math.prod(c[0])):
        for c in cells:
            if len(shapes_in[c]) < per_cell and n not in shapes_in[c]:
                shapes_in[c].add(n)
                chosen[(n, q, m)] = cells
    return chosen


def covering(cover):
    """Greedily picks shapes that hit the most open cell demand, keeping only their useful problems."""
    by_shape = defaultdict(list)
    for n, q, m, cells in candidates():
        by_shape[n].append((q, m, cells))
    reachable = set().union(*(cells for probs in by_shape.values() for _, _, cells in probs))
    need = {c: cover for c in reachable}
    chosen = {}
    while any(need.values()):
        def gain(n):
            hit = defaultdict(int)
            for _, _, cells in by_shape[n]:
                for c in cells:
                    hit[c] = 1
            return sum(min(need[c], 1) for c in hit)
        best = max(by_shape, key=lambda n: (gain(n), -math.prod(n)))
        if gain(best) == 0:
            break
        for q, m, cells in by_shape[best]:
            if any(need[c] > 0 for c in cells):
                chosen[(best, q, m)] = cells
                for c in cells:
                    need[c] = max(0, need[c] - 1)
        del by_shape[best]
    return chosen


def report(chosen):
    hits = defaultdict(int)
    for cells in chosen.values():
        for c in cells:
            hits[c] += 1
    shapes = {n for n, _, _ in chosen}
    print(f"problems {len(chosen)}, shapes {len(shapes)}, cells {len(hits)}, "
          f"cells hit once {sum(v == 1 for v in hits.values())}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('variant', choices=['v2', 'v3'])
    ap.add_argument('--per-cell', type=int, default=3)
    ap.add_argument('--cover', type=int, default=2)
    args = ap.parse_args()
    chosen = dense(args.per_cell) if args.variant == 'v2' else covering(args.cover)
    report(chosen)
    print("name,extents,q,m")
    for (n, q, m) in sorted(chosen, key=lambda k: (len(k[0]), math.prod(k[0]), k)):
        print(f"{name(n)},{name(n)},{q},{m}")


if __name__ == '__main__':
    main()
