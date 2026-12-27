"""Frames, exact moments and the order-six bound used by the programs of the paper."""
import itertools

import numpy as np


def mu(r, p, g):
    """Moments about p of the MANOVA law with keeping probability p and ratio g = d/n."""
    a, b = p * (1 - p), 1 - 2 * p
    if r == 2:
        return a * g
    if r == 3:
        return a * b * g ** 2
    if r == 4:
        return a * g ** 2 * (g * (1 - 5 * a) + 2 * a)
    if r == 5:
        return a * b * g ** 3 * (g * (1 - 2 * a) + 5 * a * (1 - g))
    if r == 6:
        w = a * g * (2 - g) + b * b * g * g
        return a * a * b * b * g ** 4 + a * g * w * w + 4 * a * a * b * b * g ** 4 * (1 - g) + a ** 3 * g ** 3 * (1 - g) ** 2
    raise ValueError(r)


def moments_brute(P, ps, rmax=6, chunk=2048):
    """(1/d) E tr (PD)^r for r <= rmax by summing over all 2^n subsets; array of shape (len(ps), rmax + 1)."""
    n, d = len(P), float(np.real(np.trace(P)))
    out = np.zeros((len(ps), rmax + 1))
    for start in range(0, 2 ** n, chunk):
        idx = np.arange(start, min(start + chunk, 2 ** n))
        bits = ((idx[:, None] >> np.arange(n)) & 1).astype(float)
        k = bits.sum(1)
        for j, p in enumerate(ps):
            w = p ** k * (1 - p) ** (n - k)
            M = P[None] * (bits - p)[:, None, :]
            M2 = M @ M
            M3 = M2 @ M
            for r, (A, B) in {2: (M, M), 3: (M2, M), 4: (M2, M2), 5: (M3, M2), 6: (M3, M3)}.items():
                if r <= rmax:
                    out[j, r] += float(w @ np.einsum("sij,sji->s", A, B).real)
    return out / d


def invariants(P):
    """E = sum |P_kl|^4, S6 = sum |P_kl|^6 (k != l), tr H^3, tr Q^3 with H = |P|^2 and Q = P^2 entrywise."""
    H = np.abs(P) ** 2
    Q = P * P
    off = H - np.diag(np.diag(H))
    return float((off ** 2).sum()), float((off ** 3).sum()), float(np.trace(H @ H @ H).real), float(np.trace(Q @ Q @ Q).real)


def sixth(P, p):
    """(1/d) E tr (Y - p)^6 by the identity of the paper."""
    n, d = len(P), float(np.real(np.trace(P)))
    g, a, b = d / n, p * (1 - p), 1 - 2 * p
    E, S6, h3, q3 = invariants(P)
    frame_part = g * (6 * a - 18 * a * g + 15 * b * b * g) * E + a * (3 * h3 + q3 - 4 * n * g ** 6) + b * b * S6
    return mu(6, p, g) + a * a * frame_part / d


def bound(p, d, n, real=False):
    """The lower bound of the sixth moment about p, for tight frames with n >= 2d."""
    g, a, b = d / n, p * (1 - p), 1 - 2 * p
    c2 = g * (1 - g) / (n - 1)
    E, S6 = n * (n - 1) * c2 ** 2, n * (n - 1) * c2 ** 3
    h3 = g ** 3 + (d * g ** 3 + E - g ** 2) ** 2 / (g * (d - 1))
    q3 = (d * g ** 3 + E) ** 2 / (d * g)
    products = 4 * h3 if real else 3 * h3 + q3
    frame_part = g * (6 * a - 18 * a * g + 15 * b * b * g) * E + a * (products - 4 * n * g ** 6) + b * b * S6
    return mu(6, p, g) + a * a * frame_part / d


def tighten(U, rounds=20000, tol=1e-14):
    """Alternate between orthonormal columns and rows of squared norm d/n."""
    n, d = U.shape
    for _ in range(rounds):
        U = np.linalg.qr(U)[0]
        nr = np.linalg.norm(U, axis=1)
        if np.max(np.abs(nr ** 2 - d / n)) < tol:
            break
        U = U / nr[:, None] * np.sqrt(d / n)
    return np.linalg.qr(U)[0]


def random_frame(n, d, rng, real=False):
    U = rng.standard_normal((n, d))
    if not real:
        U = U + 1j * rng.standard_normal((n, d))
    U = tighten(U)
    return U @ U.conj().T


def primes_between(lo, hi, residue):
    return [q for q in range(lo, hi) if q % 4 == residue and all(q % m for m in range(2, int(q ** 0.5) + 1))]


def paley(q):
    """Conjugate Gram projection of the Paley frame of q + 1 vectors in dimension (q + 1)/2, q an odd prime."""
    squares = {x * x % q for x in range(1, q)}
    chi = np.array([0] + [1 if x in squares else -1 for x in range(1, q)], float)
    S = np.ones((q + 1, q + 1))
    S[0, 0] = 0
    S[1:, 1:] = chi[(np.arange(q)[None, :] - np.arange(q)[:, None]) % q]
    if q % 4 == 3:
        S[1:, 0] = -1
        return 0.5 * np.eye(q + 1) + 1j * S / (2 * q ** 0.5)
    return 0.5 * np.eye(q + 1) + S / (2 * q ** 0.5)


def weyl_heisenberg_sic(d):
    """The SIC frames of dimensions 2 and 3 used in the checks."""
    w = np.exp(2j * np.pi / 3)
    if d == 2:
        V = [[1, 0]] + [[3 ** -0.5, (2 / 3) ** 0.5 * w ** k] for k in range(3)]
    else:
        f = np.array([0, 1, -1]) / 2 ** 0.5
        V = [np.roll(f, s) * w ** (t * np.arange(3)) for s in range(3) for t in range(3)]
    V = np.array(V, complex)
    return V.conj() @ V.T / d


GROUP_44 = (4, 4)
SET_COMPLEX = ((0, 0), (0, 1), (0, 2), (1, 0), (2, 3), (3, 0))
GROUP_2222 = (2, 2, 2, 2)
SET_REAL = ((0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 1, 0), (0, 1, 0, 0), (1, 0, 0, 0), (1, 1, 1, 1))


def harmonic(mods, D):
    """Gram projection of the harmonic frame of the subset D of the group Z_mods."""
    el = list(itertools.product(*[range(m) for m in mods]))
    chi = np.array([[np.exp(2j * np.pi * sum(k[i] * x[i] / mods[i] for i in range(len(mods)))) for x in D] for k in el])
    P = chi @ chi.conj().T / len(el)
    P[np.abs(P.real) < 1e-12] = 1j * P[np.abs(P.real) < 1e-12].imag
    return P


def triple_phases(P):
    n = len(P)
    z = np.array([P[i, j] * P[j, k] * P[k, i] for i, j, k in itertools.combinations(range(n), 3)])
    return np.angle(z[np.abs(z) > 1e-12])
