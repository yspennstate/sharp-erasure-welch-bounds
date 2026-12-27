"""Exact sixth moment of a random subframe of a unit norm tight frame, checked against all subsets."""
import itertools

import numpy as np

rng = np.random.default_rng(11)


def mu6(p, g):
    a, b = p * (1 - p), 1 - 2 * p
    w = a * g * (2 - g) + b * b * g * g
    return a * a * b * b * g ** 4 + a * g * w * w + 4 * a * a * b * b * g ** 4 * (1 - g) + a ** 3 * g ** 3 * (1 - g) ** 2


def brute(P, ps):
    n, d = len(P), float(np.real(np.trace(P)))
    totals = np.zeros(len(ps))
    for start in range(0, 2 ** n, 2048):
        idx = np.arange(start, min(start + 2048, 2 ** n))
        bits = ((idx[:, None] >> np.arange(n)) & 1).astype(float)
        k = bits.sum(1)
        for j, p in enumerate(ps):
            M = P[None] * (bits - p)[:, None, :]
            M3 = M @ M @ M
            tr = np.einsum("sij,sji->s", M3, M3).real
            totals[j] += float((p ** k * (1 - p) ** (n - k)) @ tr)
    return totals / d


def formula(P, p):
    n, d = len(P), float(np.real(np.trace(P)))
    g, a, b = d / n, p * (1 - p), 1 - 2 * p
    A = np.abs(P - np.diag(np.diag(P)))
    e4, e6 = float((A ** 4).sum()), float((A ** 6).sum()) / 2
    z = np.array([P[i, j] * P[j, k] * P[k, i] for i, j, k in itertools.combinations(range(n), 3)])
    zz, re2 = float((np.abs(z) ** 2).sum()), float((z.real ** 2).sum())
    excess = a * a * g * (6 * a * (1 - g) + 15 * b * b * g) * e4 + 12 * a ** 3 * (zz + re2) + 2 * a * a * b * b * e6
    return mu6(p, g) + excess / d


def frame(n, d, real):
    U = rng.standard_normal((n, d)) + (0 if real else 1j * rng.standard_normal((n, d)))
    for _ in range(20000):
        U, _r = np.linalg.qr(U)
        nr = np.linalg.norm(U, axis=1)
        if np.max(np.abs(nr ** 2 - d / n)) < 1e-14:
            break
        U = U / nr[:, None] * np.sqrt(d / n)
    U, _r = np.linalg.qr(U)
    return U @ U.conj().T


if __name__ == "__main__":
    ps = (0.07, 0.3, 0.5, 0.8)
    worst = 0.0
    for n, d in [(4, 2), (5, 3), (7, 3), (8, 4), (10, 4), (11, 7), (12, 5)]:
        for real in (True, False):
            P = frame(n, d, real)
            assert np.max(np.abs(np.diag(P) - d / n)) < 1e-9
            for p, val in zip(ps, brute(P, ps)):
                worst = max(worst, abs(val - formula(P, p)) / max(val, 1e-12))
        print("n", n, "d", d, "largest relative error so far", worst, flush=True)
