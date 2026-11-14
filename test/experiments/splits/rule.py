#!/usr/bin/env python3
"""A selection rule for the ttm configuration, checked against the oracle.

The rule decides from what the plan knows before running: calls L and gemm rows per number of fused
modes r, K, m, the total work and the cores P. It picks the number of fused modes, the threads T,
the split P_loop x P_blas and the chunks of cases 6 and 7:

  1. small work      T = largest power of two with work / T >= w_thread, at most P
  2. fused modes     the largest r that still gives at least T calls, otherwise r = 1 (most calls)
  3. L >= T          par-loop T x 1; if the gemm is bandwidth bound (FLOP per byte below ai), T/2 x 1
  4. L <  T          P_loop = largest power of two <= L, P_blas = T / P_loop
  5. cases 6 and 7   m = 1: T chunks on T x 1, otherwise one call on 1 x T

The oracle is the best measured configuration per problem. Efficiency = t_oracle / t_choice, 1 is
perfect. The parameters w_thread and ai are fitted on the training file and checked on the test files.
Baselines: the heuristic of the dissertation (combined), always par-loop, always par-blas.

Usage: rule.py train.csv test.csv [more test files]
"""
import csv
import itertools
import math
import sys
from collections import defaultdict


# extents of the named shapes of splits.cpp, the others carry them in their name
NAMED = {'cesm': (26, 1800, 3600), 'hurricane': (100, 500, 500, 13), 'nyx/2': (256, 512, 512, 6),
         'qmcpack': (69, 69, 115, 288), 'miranda': (256, 384, 384, 7), 'jicf': (1500, 130, 43, 18),
         's3d-tucker': (500, 500, 13, 11, 4), 'synth6': (32, 32, 32, 32, 16, 16), 'synth7': (16, 16, 16, 16, 16, 16, 8)}


def extents(shape):
    return NAMED.get(shape) or tuple(int(e) for e in shape.split('-')[0].split('x'))


def load(path):
    probs = defaultdict(lambda: {'cfg': {}, 'r': {}, 'all': []})
    P = 0
    for r in csv.DictReader(l for l in open(path) if not l.startswith('#')):
        if r['status'] != 'measured':
            continue
        key = (r['shape'], int(r['q']), int(r['m']))
        pr = probs[key]
        pr['case'] = r['case']
        pr['k'] = int(r['k'])
        pr['m'] = int(r['m'])
        pr['size'] = math.prod(extents(r['shape']))
        loop, blas, chunks, fused = int(r['loop']), int(r['blas']), int(r['chunks']), int(r['fused'])
        pr['all'].append(float(r['median_ms']))                  # the oracle also sees the compact placement
        if (r.get('place') or 'spread') == 'spread':
            pr['cfg'][(fused, loop, blas, chunks)] = float(r['median_ms'])
        if r['case'] == '8':
            pr['r'][fused] = (int(r['calls']), int(r['rows']))
        P = max(P, loop * blas)
    return dict(probs), P


def pow2_floor(x):
    return 1 << max(0, int(math.floor(math.log2(max(1, x)))))


def rule(pr, P, w_thread, ai):
    work = 2 * pr['size'] * pr['m']
    T = min(P, pow2_floor(work / w_thread))
    if pr['case'] != '8':
        if pr['m'] == 1 and T > 1:
            return (0, T, 1, T)
        return (0, 1, T, 1)
    rs = sorted(pr['r'])
    enough = [r for r in rs if pr['r'][r][0] >= T]
    r = max(enough) if enough else min(rs)
    L, rows = pr['r'][r]
    if L >= T:
        k, m = pr['k'], pr['m']
        intensity = 2 * rows * k * m / (8 * (rows * k + rows * m + k * m))
        loop = T // 2 if intensity < ai and T > 1 else T
        return (r, loop, 1, 1)
    loop = pow2_floor(L)
    return (r, loop, T // loop, 1)


def dissertation(pr, P):
    """The combined heuristic of TLIB: par-loop with subtensors, par-loop with slices or par-blas with subtensors."""
    if pr['case'] != '8':
        return (0, 1, P, 1)
    rs = sorted(pr['r'])
    rmax = max(rs)
    outer = pr['r'][rmax][0]
    inner_outer = pr['r'][min(rs)][0]
    if outer >= P:
        return (rmax, P, 1, 1)
    if inner_outer >= P:
        return (min(rs), P, 1, 1)
    return (rmax, 1, P, 1)


def always_loop(pr, P):
    return (1 if pr['case'] == '8' else 0, P, 1, P if pr['case'] != '8' else 1)


def always_blas(pr, P):
    return (max(pr['r']) if pr['case'] == '8' else 0, 1, P, 1)


def lookup(pr, cfg, P):
    """Time of cfg; chunks of cases 6 and 7 equal P_loop. Falls back to all P threads if T < P was not measured."""
    if cfg in pr['cfg']:
        return pr['cfg'][cfg]
    r, loop, blas, chunks = cfg
    scale = P // max(1, loop * blas)
    alt = (r, loop * scale, blas, chunks * scale if chunks > 1 else 1) if blas == 1 else (r, loop, blas * scale, chunks)
    return pr['cfg'].get(alt)


def evaluate(probs, P, choose):
    eff = []
    missing = 0
    for pr in probs.values():
        t = lookup(pr, choose(pr, P), P)
        if t is None:
            missing += 1
            continue
        eff.append(min(pr['all']) / t)
    geo = math.exp(sum(map(math.log, eff)) / len(eff))
    eff.sort()
    return {'geo': geo, 'median': eff[len(eff)//2], 'within10': sum(e >= 1/1.1 for e in eff) / len(eff),
            'worst5': eff[len(eff)//20], 'n': len(eff), 'missing': missing}


def fit(probs, P):
    best = None
    for w, ai in itertools.product([1e5, 3e5, 1e6, 3e6, 1e7, 3e7, 1e8], [0, 0.5, 1, 2, 4, 8, 16]):
        s = evaluate(probs, P, lambda pr, P: rule(pr, P, w, ai))['geo']
        if best is None or s > best[0]:
            best = (s, w, ai)
    return best[1], best[2]


def row(name, s):
    return (f"| {name} | {s['geo']:.3f} | {s['median']:.3f} | {s['within10']:.0%} | {s['worst5']:.2f} | "
            f"{s['n']}{' (+' + str(s['missing']) + ' ohne Messung)' if s['missing'] else ''} |")


def main(train, tests):
    probs, P = load(train)
    w, ai = fit(probs, P)
    print(f"Fitted on {train.split('/')[-1]} (P = {P}): w_thread = {w:.0e} FLOP, ai = {ai}\n")
    for path in [train] + tests:
        pr, Pt = load(path)
        print(f"### {path.split('/')[-1]}{' (training)' if path == train else ''}")
        print("| choice | geo-mean efficiency | median | within 10 % of oracle | worst 5 % | problems |")
        print("|---|---|---|---|---|---|")
        print(row('rule', evaluate(pr, Pt, lambda p, P: rule(p, P, w, ai))))
        print(row('dissertation (combined)', evaluate(pr, Pt, dissertation)))
        print(row('always par-loop', evaluate(pr, Pt, always_loop)))
        print(row('always par-blas', evaluate(pr, Pt, always_blas)))
        print()


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
