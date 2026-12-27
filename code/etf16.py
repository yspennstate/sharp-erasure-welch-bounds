"""Harmonic equiangular tight frames of 16 vectors in C^6 from difference sets in the groups of order 16."""
import itertools
from collections import Counter

import numpy as np

from exact6 import brute, formula, mu6

groups = {"Z2^4": (2, 2, 2, 2), "Z4xZ2xZ2": (4, 2, 2), "Z4xZ4": (4, 4), "Z8xZ2": (8, 2), "Z16": (16,)}
ps = (0.3, 0.5, 0.8)
for name, mods in groups.items():
    el = list(itertools.product(*[range(m) for m in mods]))
    found = {}
    for D in itertools.combinations(el, 6):
        diff = Counter(tuple((x - y) % m for x, y, m in zip(g, h, mods)) for g in D for h in D if g != h)
        if len(diff) != 15 or set(diff.values()) != {2}:
            continue
        chi = np.array([[np.exp(2j * np.pi * sum(k[i] * g[i] / mods[i] for i in range(len(mods)))) for g in D] for k in el])
        P = chi @ chi.conj().T / 16
        A = np.abs(P - np.diag(np.diag(P)))
        assert np.max(np.abs(A[A > 1e-9] - 0.125)) < 1e-12 and np.abs(P @ P - P).max() < 1e-12
        re2 = sum((P[i, j] * P[j, k] * P[k, i]).real ** 2 for i, j, k in itertools.combinations(range(16), 3))
        found.setdefault(round(float(re2) / 0.125 ** 6, 6), P)
    print(name, "values of the sum over 560 triples of cos^2 of the phase:", sorted(found))
    for key, P in sorted(found.items()):
        exact = brute(P, ps)
        print("   cos2 sum", key)
        for p, v in zip(ps, exact):
            print("     p=%.1f  sixth moment about p %.12f  formula %.12f  MANOVA %.12f" % (p, v, formula(P, p), mu6(p, 6 / 16)))
