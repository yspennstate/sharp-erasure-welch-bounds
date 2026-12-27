"""Sharper bounds: centred and raw sixth moment, raw fifth moment identity, and the MANOVA identity in exact arithmetic.

Claims, for every P = projection with constant diagonal g = d/n, E4 = sum_{k != l} |P_kl|^4, a = alpha(1-alpha):
 (C6) (1/d) E tr(Y-alpha)^6 - MANOVA  >=  a^2 g (6 a (1-g) + 15 (1-2 alpha)^2 g) E4/d
 (R5) (1/d) E tr Y^5 - MANOVA          =  5 a^2 (alpha (1-g) + g (1-alpha)) E4/d
 (R6) (1/d) E tr Y^6 - MANOVA          >=  a^2 (15 (alpha (1-g) + g (1-alpha))^2 + 6 a g (1-g)) E4/d
"""
import itertools
from fractions import Fraction as F
from math import comb

import numpy as np

from mom6 import NC, Problem, manova
from proof6 import frame


def manova_exact(al, g, r):
    m = [al * (1 - al) ** j + (1 - al) * (-al) ** j for j in range(r + 1)]
    k = [F(0)] * (r + 1)
    for j in range(1, r + 1):
        s = F(0)
        for p in NC[j]:
            if p != [j]:
                t = F(1)
                for q in p:
                    t *= k[q]
                s += t
        k[j] = m[j] - s
    tot = F(0)
    for p in NC[r]:
        t = F(1)
        for q in p:
            t *= k[q]
        tot += t * g ** (r - len(p))
    return tot


bad = 0
for al in [F(i, 11) for i in range(1, 10)]:
    for g in [F(j, 13) for j in range(1, 10)]:
        a, b = al * (1 - al), 1 - 2 * al
        R = (a * a * b * b * g ** 5 + a * g * g * (a * g * (2 - g) + b * b * g * g) ** 2
             + 4 * a * a * b * b * g ** 5 * (1 - g) + a ** 3 * g ** 4 * (1 - g) ** 2) / g
        bad += R != manova_exact(al, g, 6)
print("exact MANOVA identity, points that fail (81 points, degrees at most 6):", bad)


def raw(P, alpha, r):
    n = len(P)
    bits = np.array(list(itertools.product((0, 1), repeat=n)), float)
    w = alpha ** bits.sum(1) * (1 - alpha) ** (n - bits.sum(1))
    M = P[None] * bits[:, None, :]
    X = M.copy()
    for _ in range(r - 1):
        X = X @ M
    return float(np.einsum("s,sii->", w, X).real) / np.real(np.trace(P))


rng = np.random.default_rng(9)
c6, r5, r6 = 9e9, 0.0, 9e9
for n, d in [(3, 1), (3, 2), (4, 2), (5, 2), (5, 4), (7, 3), (8, 7), (9, 8), (10, 9), (11, 10), (11, 3), (12, 6)]:
    for real, st in ((True, False), (False, False), (False, True)):
        P = frame(n, d, real, st)
        off = np.abs(P - np.diag(np.diag(P)))
        e4, g = float(np.sum(off ** 4)), d / n
        for alpha in (0.02, 0.3, 0.5, 0.77, 0.98):
            a = alpha * (1 - alpha)
            s = alpha * (1 - g) + g * (1 - alpha)
            ex = Problem(n, d, alpha, 6, False).moment(P)[0] - manova(alpha, g, 6)
            c6 = min(c6, ex - a * a * g * (6 * a * (1 - g) + 15 * (1 - 2 * alpha) ** 2 * g) * e4 / d)
            man = [sum(comb(r, j) * alpha ** (r - j) * (manova(alpha, g, j) if j else 1.0) for j in range(r + 1))
                   for r in (5, 6)]
            r5 = max(r5, abs(raw(P, alpha, 5) - man[0] - 5 * a * a * s * e4 / d))
            r6 = min(r6, raw(P, alpha, 6) - man[1] - a * a * (15 * s * s + 6 * a * g * (1 - g)) * e4 / d)
print("C6 excess minus bound, smallest:", c6)
print("R5 identity, largest error:", r5)
print("R6 excess minus bound, smallest:", r6)
