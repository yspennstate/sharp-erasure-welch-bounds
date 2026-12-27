"""Equiangular frames from skew conference matrices attain the order-six bound (n = q+1, q = 3 mod 4)."""
import itertools

import numpy as np

from exact6 import brute, formula
from sharp6 import bound


def paley_skew(q):
    squares = {x * x % q for x in range(1, q)}
    chi = lambda x: 0 if x % q == 0 else (1 if x % q in squares else -1)
    S = np.zeros((q + 1, q + 1))
    S[0, 1:], S[1:, 0] = 1, -1
    for i in range(q):
        for j in range(q):
            S[i + 1, j + 1] = chi(j - i)
    return S


ps = (0.1, 0.35, 0.5, 0.9)
for q in (3, 7, 11):
    n, S = q + 1, paley_skew(q)
    d = n // 2
    assert np.array_equal(S, -S.T) and np.array_equal(S @ S.T, q * np.eye(n))
    P = 0.5 * np.eye(n) + 1j * S / (2 * q ** 0.5)
    assert np.abs(P @ P - P).max() < 1e-12
    for p, v in zip(ps, brute(P, ps)):
        print("skew q=%d n=%d d=%d p=%.2f value %.14f difference from bound %.1e" % (q, n, d, p, v, v - bound(p, d, n, False)))

for real_d in range(2, 12):
    bad = []
    for n in range(2 * real_d, 8 * real_d * real_d):
        g = real_d / n
        e4 = n * g * g * (1 - g) ** 2 / (n - 1)
        slope = 6 * g - 18 * g * g + 8 * (real_d * g ** 3 + e4 - g * g) / (g * (real_d - 1))
        if slope < 0:
            bad.append(n)
    if bad:
        print("real monotonicity fails: d =", real_d, "n from", bad[0], "to", bad[-1], "count", len(bad))
