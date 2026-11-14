#!/usr/bin/env python3
"""Compares the dense grid v2 with the covering set v3 per target cell of cover.py.

A unit is one problem and one number of fused modes (case 8) or one problem (cases 6 and 7).
Per unit:
  old     best corner with all P threads: P x 1 or 1 x P, in cases 6 and 7 one call
  best    best configuration of the unit: any split, fewer threads, chunks
  winner  corner, inner (P_loop and P_blas above 1 with all P threads) or fewer (T < P)
Per cell: the median gain best/old and the most frequent winner. The script reports how often
both sets agree on the winner and how close their median gains are, and summarises each set.

Usage: cells.py v2.csv v3.csv
"""
import csv
import math
import sys
from collections import Counter, defaultdict

sys.path.insert(0, __file__.rsplit('/', 1)[0])
from cover import bin_calls, bin_flop, bin_k, bin_m          # noqa: E402  same cells as the selection


def load(path):
    rows = [r for r in csv.DictReader(l for l in open(path) if not l.startswith('#'))
            if r['status'] == 'measured']
    for r in rows:
        for k in ('p', 'q', 'fused', 'm', 'calls', 'rows', 'k', 'loop', 'blas', 'chunks'):
            r[k] = int(r[k])
        r['g'] = float(r['gflops'])
        r['T'] = r['loop'] * r['blas']
    return rows


def units(rows):
    P = max(r['T'] for r in rows)
    groups = defaultdict(list)
    for r in rows:
        groups[(r['shape'], r['q'], r['m'], r['fused'] if r['case'] == '8' else 0)].append(r)
    out = []
    for (shape, q, m, fused), g in groups.items():
        full = [r for r in g if r['T'] == P]
        if r_case(g) == '8':
            old = max((r for r in full if r['loop'] == P or r['blas'] == P), key=lambda r: r['g'])
            r0 = g[0]
            cell = ('8', bin_calls(r0['calls']), bin_flop(2*r0['rows']*r0['k']*m), bin_k(r0['k']), bin_m(m))
        else:
            old = max((r for r in full if r['chunks'] == 1 and r['loop'] == 1), key=lambda r: r['g'])
            size = math.prod(int(e) for e in shape.split('-')[0].split('x'))
            cell = ('6/7', bin_flop(2*size*m), bin_k(g[0]['k']), bin_m(m))
        best = max(g, key=lambda r: r['g'])
        winner = ('fewer' if best['T'] < P else
                  'corner' if best['loop'] == P or best['blas'] == P else 'inner')
        out.append({'cell': cell, 'gain': best['g'] / old['g'], 'winner': winner, 'case': cell[0],
                    'best': best, 'shape': shape, 'q': q, 'm': m, 'fused': fused})
    return out, P


def r_case(g):
    return g[0]['case']


def summary(name, us):
    geo = lambda v: math.exp(sum(map(math.log, v)) / len(v))
    print(f"\n### {name}: {len({u['shape'] for u in us})} shapes, {len(us)} units, {len({u['cell'] for u in us})} cells")
    print("| case | units | geo-mean best/old | max | > 5 % | winner corner / inner / fewer threads |")
    print("|---|---|---|---|---|---|")
    for case in ('8', '6/7'):
        v = [u for u in us if u['case'] == case]
        if not v:
            continue
        c = Counter(u['winner'] for u in v if u['gain'] > 1.05)
        print(f"| {case} | {len(v)} | {geo([u['gain'] for u in v]):.3f} | {max(u['gain'] for u in v):.2f} | "
              f"{sum(u['gain'] > 1.05 for u in v)} | {c['corner']} / {c['inner']} / {c['fewer']} |")


def per_cell(us):
    cells = defaultdict(list)
    for u in us:
        cells[u['cell']].append(u)
    return {c: (sorted(u['gain'] for u in v)[len(v)//2],
                Counter(u['winner'] if u['gain'] > 1.05 else 'corner' for u in v).most_common(1)[0][0])
            for c, v in cells.items()}


def main(p2, p3):
    u2, P = units(load(p2))
    u3, _ = units(load(p3))
    summary('v2 (dense grid)', u2)
    summary('v3 (covering set)', u3)
    c2, c3 = per_cell(u2), per_cell(u3)
    common = sorted(set(c2) & set(c3))
    same = sum(c2[c][1] == c3[c][1] for c in common)
    close = sum(abs(math.log(c2[c][0] / c3[c][0])) < math.log(1.10) for c in common)
    print(f"\nCells in both sets: {len(common)} of {len(set(c2) | set(c3))}")
    print(f"same winner class: {same} ({same/len(common):.0%}), median gain within 10 %: {close} ({close/len(common):.0%})")
    print("\nCells where the sets disagree on the winner (median gain v2 / v3):")
    for c in common:
        if c2[c][1] != c3[c][1]:
            print(f"  {c}: v2 {c2[c][1]} {c2[c][0]:.2f}  v3 {c3[c][1]} {c3[c][0]:.2f}")
    print("\nTop units of v3 by gain:")
    for u in sorted(u3, key=lambda u: -u['gain'])[:12]:
        b = u['best']
        print(f"  {u['shape']:<18} q={u['q']} m={u['m']:<4} r={u['fused']} {u['gain']:.2f}x  "
              f"{b['loop']}x{b['blas']} T={b['T']} chunks={b['chunks']} calls={b['calls']} gemm {b['rows']}x{b['k']}x{b['m']}")


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
