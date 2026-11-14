#!/usr/bin/env python3
"""Compares cold measurements of splits.cpp taken with different FLUSH variants (flush.h).

Every variant was measured in several rounds on the same problems. Per variant it reports
  spread         (max - min) / median of one measurement point within one run, by call duration
  repeatability  (max - min) / mean of the medians of one point over the rounds
  level          geo-mean of the median against the first variant, so a cold flush that leaves
                 data behind shows up as faster
  winner         share of problems whose best configuration is the same in every round

Usage: flush_compare.py variant=file,file,... [variant=file,...]
"""
import csv
import math
import statistics
import sys
from collections import defaultdict


def load(path):
    out = {}
    for r in csv.DictReader(l for l in open(path) if not l.startswith('#')):
        if r['status'] != 'measured':
            continue
        key = (r['shape'], r['q'], r['m'], r['fused'], r['loop'], r['blas'], r['chunks'], r.get('place') or 'spread')
        out[key] = (float(r['median_ms']), float(r['min_ms']), float(r['max_ms']))
    return out


def geo(xs):
    return math.exp(sum(map(math.log, xs)) / len(xs))


def duration(ms):
    return '< 0.1 ms' if ms < 0.1 else '0.1-1 ms' if ms < 1 else '1-10 ms' if ms < 10 else '>= 10 ms'


def winners(run):
    best = {}
    for key, (med, _, _) in run.items():
        prob = key[:3]
        if prob not in best or med < best[prob][1]:
            best[prob] = (key[3:], med)
    return {prob: cfg for prob, (cfg, _) in best.items()}


def main(args):
    variants = {}
    for a in args:
        name, files = a.split('=')
        variants[name] = [load(f) for f in files.split(',')]
    common = set.intersection(*(set(run) for runs in variants.values() for run in runs))
    first = next(iter(variants))
    base = {k: statistics.median(run[k][0] for run in variants[first]) for k in common}
    classes = ['< 0.1 ms', '0.1-1 ms', '1-10 ms', '>= 10 ms']
    print(f"{len(common)} measurement points in every run\n")
    print("| variant | spread " + " | spread ".join(classes) + " | repeatability | level vs " + first + " | same winner |")
    print("|---|" + "---|" * (len(classes) + 3))
    for name, runs in variants.items():
        spread = defaultdict(list)
        for run in runs:
            for k in common:
                med, lo, hi = run[k]
                spread[duration(base[k])].append((hi - lo) / med)
        repeat = [(max(r[k][0] for r in runs) - min(r[k][0] for r in runs)) / statistics.mean(r[k][0] for r in runs) for k in common]
        level = geo([statistics.median(r[k][0] for r in runs) / base[k] for k in common])
        ws = [winners({k: r[k] for k in common}) for r in runs]
        same = sum(all(w[p] == ws[0][p] for w in ws) for p in ws[0]) / len(ws[0])
        cells = " | ".join(f"{statistics.median(spread[c]):.0%} ({len(spread[c]) // len(runs)})" if spread[c] else "-" for c in classes)
        print(f"| {name} | {cells} | {statistics.median(repeat):.1%} | {level:.3f} | {same:.0%} of {len(ws[0])} |")


if __name__ == '__main__':
    main(sys.argv[1:])
