#!/usr/bin/env python3
"""Compares the placements spread and compact of splits.cpp.

Pairs every compact measurement with the spread one of the same configuration and reports
  per thread count T   geo-mean compact / spread and the share where compact is at least 5 % faster
  per work class       the same over all T < P
  oracle               how often the best configuration of a problem is compact, and how much faster
                       the oracle gets when it may choose compact
  one socket           the best configuration with at most P/2 threads placed compact against the
                       best one overall, i.e. what one socket alone achieves

Usage: place.py result.csv
"""
import csv
import math
import sys
from collections import defaultdict


def geo(xs):
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float('nan')


def work_class(flop):
    return '< 1 MFLOP' if flop < 1e6 else '1-100 MFLOP' if flop < 1e8 else '0.1-10 GFLOP' if flop < 1e10 else '> 10 GFLOP'


def main(path):
    rows = [r for r in csv.DictReader(l for l in open(path) if not l.startswith('#')) if r['status'] == 'measured']
    t, flop = {}, {}
    for r in rows:
        prob = (r['shape'], r['q'], r['m'])
        t[prob + (r['fused'], int(r['loop']), int(r['blas']), r['chunks'], r['place'])] = float(r['median_ms'])
        flop[prob] = float(r['gflops']) * float(r['median_ms']) * 1e6
    P = max(k[4] * k[5] for k in t)
    pairs = [(k, t[k[:-1] + ('spread',)] / v) for k, v in t.items() if k[-1] == 'compact' and k[:-1] + ('spread',) in t]
    print(f"{path.split('/')[-1]}: P = {P}, {len(t)} measurements, {len(pairs)} compact/spread pairs\n")

    print("speedup = spread / compact, above 1 means compact is faster\n")
    print("| T | pairs | geo-mean speedup | compact >= 5 % faster | spread >= 5 % faster |")
    print("|---|---|---|---|---|")
    byT = defaultdict(list)
    for k, s in pairs:
        byT[k[4] * k[5]].append(s)
    for T in sorted(byT, reverse=True):
        x = byT[T]
        print(f"| {T} | {len(x)} | {geo(x):.3f} | {sum(v >= 1.05 for v in x) / len(x):.0%} | {sum(v <= 1/1.05 for v in x) / len(x):.0%} |")

    print("\n| work | pairs | geo-mean speedup | compact >= 5 % faster |")
    print("|---|---|---|---|")
    byW = defaultdict(list)
    for k, s in pairs:
        byW[work_class(flop[k[:3]])].append(s)
    for w in ['< 1 MFLOP', '1-100 MFLOP', '0.1-10 GFLOP', '> 10 GFLOP']:
        if byW[w]:
            print(f"| {w} | {len(byW[w])} | {geo(byW[w]):.3f} | {sum(v >= 1.05 for v in byW[w]) / len(byW[w]):.0%} |")

    probs = defaultdict(dict)
    for k, v in t.items():
        probs[k[:3]][k[3:]] = v
    gain, compact_best, socket = [], 0, []
    byWg = defaultdict(list)
    for p, cfgs in probs.items():
        best_all = min(cfgs.values())
        best_spread = min(v for c, v in cfgs.items() if c[-1] == 'spread')
        gain.append(best_spread / best_all)
        byWg[work_class(flop[p])].append(best_spread / best_all)
        compact_best += min(cfgs, key=cfgs.get)[-1] == 'compact'
        one = [v for c, v in cfgs.items() if c[1] * c[2] <= P // 2 and (c[-1] == 'compact' or c[1] * c[2] == 1)]
        if one:
            socket.append(min(one) / best_all)
    print(f"\nProblems {len(probs)}: the best configuration is compact for {compact_best / len(probs):.0%}")
    print(f"Oracle with compact against oracle without: geo-mean {geo(gain):.3f}, "
          f"at least 5 % faster for {sum(g >= 1.05 for g in gain) / len(gain):.0%} of the problems")
    for w in ['< 1 MFLOP', '1-100 MFLOP', '0.1-10 GFLOP', '> 10 GFLOP']:
        if byWg[w]:
            print(f"  {w}: {len(byWg[w])} problems, geo-mean {geo(byWg[w]):.3f}")
    if socket:
        print(f"Best on one socket (T <= {P // 2}, compact) against the best overall: geo-mean time ratio {geo(socket):.3f}, "
              f"{sum(s <= 1.0 for s in socket) / len(socket):.0%} of the problems need no second socket")


if __name__ == '__main__':
    main(sys.argv[1])
