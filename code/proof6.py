"""Check the chaos decomposition of E tr (P diag eta)^6 and the lower bound it gives.

P: n x n projection of rank d with diagonal g = d/n; eta_k = xi_k - alpha; a = alpha(1-alpha), b = 1-2 alpha.
"""
import itertools

import numpy as np

from mom6 import Problem, manova

rng = np.random.default_rng(5)


def frame(n, d, real, structured=False):
    if structured:                                   # characters of Z/n, frequencies 0..d-1
        U = np.exp(2j * np.pi * np.outer(np.arange(n), rng.choice(n, d, replace=False)) / n) / np.sqrt(n)
    else:
        U = rng.standard_normal((n, d)) + (0 if real else 1j * rng.standard_normal((n, d)))
        for _ in range(20000):
            U, _r = np.linalg.qr(U)
            nr = np.linalg.norm(U, axis=1)
            if np.max(np.abs(nr ** 2 - d / n)) < 1e-14:
                break
            U = U / nr[:, None] * np.sqrt(d / n)
        U, _r = np.linalg.qr(U)
    return U @ U.conj().T


def parts(P, alpha):
    n = len(P)
    g = np.real(np.trace(P)) / n
    a, b = alpha * (1 - alpha), 1 - 2 * alpha
    c = 2 * a * g * (1 - g) + b * b * g * g
    deg0 = a * a * b * b * g ** 5 * n
    deg1 = 0.0
    for l in range(n):
        Bl = P @ np.diag(np.abs(P[:, l]) ** 2) @ P
        C = a * Bl + c * np.outer(P[:, l], P[:, l].conj())
        deg1 += a * np.linalg.norm(C) ** 2
    deg2 = 0.0
    for k, l in itertools.combinations(range(n), 2):
        x = abs(P[k, l]) ** 2
        deg2 += a * a * b * b * (8 * g ** 4 * x + 26 * g * g * x * x + 2 * x ** 3)
    deg3 = 0.0
    for i, j, k in itertools.combinations(range(n), 3):
        x, y, w = abs(P[i, j]) ** 2, abs(P[j, k]) ** 2, abs(P[k, i]) ** 2
        z = P[i, j] * P[j, k] * P[k, i]
        s2, q = x + y + w, x * y + y * w + w * x
        deg3 += a ** 3 * (2 * g * g * q + 4 * g * s2 * z.real + 12 * z.real ** 2 + 6 * abs(z) ** 2)
    off = np.abs(P - np.diag(np.diag(P)))
    return deg0 + deg1 + deg2 + deg3, np.sum(off ** 4), g, a, b


worst_id, worst_gap, worst_mv = 0.0, 9e9, 0.0
for alpha in (0.05, 0.3, 0.5, 0.77, 0.95):
    for g in np.linspace(0.02, 1.0, 50):
        a, b = alpha * (1 - alpha), 1 - 2 * alpha
        rand = (a * a * b * b * g ** 5 + a * g * g * (a * g * (2 - g) + b * b * g * g) ** 2
                + 4 * a * a * b * b * g ** 5 * (1 - g) + a ** 3 * g ** 4 * (1 - g) ** 2) / g
        worst_mv = max(worst_mv, abs(rand - manova(alpha, g, 6)))
for n, d in [(3, 1), (3, 2), (4, 2), (5, 2), (5, 4), (7, 3), (8, 7), (9, 4), (10, 9), (11, 3)]:
    for real, st in ((True, False), (False, False), (False, True)):
        P = frame(n, d, real, st)
        for alpha in (0.05, 0.3, 0.5, 0.77):
            tot, e4, g, a, b = parts(P, alpha)
            exact = Problem(n, d, alpha, 6, False).moment(P)[0]
            worst_id = max(worst_id, abs(tot / d - exact))
            m = min(g, 1 - g)
            low = a * a * m * (a * (6 - 7 * m) + 15 * b * b * m) * e4 / d
            worst_gap = min(worst_gap, (exact - manova(alpha, g, 6)) - low)
print("MANOVA sixth moment = diagonal chaos terms, largest error:", worst_mv)
print("decomposition against the sum over all subsets, largest error:", worst_id)
print("excess minus the claimed lower bound, smallest value:", worst_gap)
