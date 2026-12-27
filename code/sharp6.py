"""Sharp order-six bound: every tight frame with n >= 2d, equality for SIC frames; a stronger one for real frames."""
import itertools

import numpy as np

from exact6 import brute, formula, frame, mu6, rng


def bound(p, d, n, real):
    g, a, b = d / n, p * (1 - p), 1 - 2 * p
    c2 = g * (1 - g) / (n - 1)
    e4, s6 = n * (n - 1) * c2 ** 2, n * (n - 1) * c2 ** 3
    h = g ** 3 + (d * g ** 3 + e4 - g ** 2) ** 2 / (g * (d - 1)) - 3 * g ** 2 * e4 - n * g ** 6
    q = (d * g ** 3 + e4) ** 2 / (d * g) - 3 * g ** 2 * e4 - n * g ** 6
    triples = 4 * h if real else 3 * h + q
    excess = a * a * g * (6 * a * (1 - g) + 15 * b * b * g) * e4 + a ** 3 * triples + a * a * b * b * s6
    return mu6(p, g) + excess / d


def sic(d):
    if d == 2:
        w = np.exp(2j * np.pi / 3)
        V = [[1, 0]] + [[3 ** -0.5, (2 / 3) ** 0.5 * w ** k] for k in range(3)]
    else:
        w = np.exp(2j * np.pi / 3)
        f = np.array([0, 1, -1]) / 2 ** 0.5
        V = [np.roll(f, s) * w ** (t * np.arange(3)) for s in range(3) for t in range(3)]
    V = np.array(V, complex)
    return d / d ** 2 * V.conj() @ V.T


ps = (0.1, 0.35, 0.5, 0.9)
for d in (2, 3):
    P = sic(d)
    assert np.abs(P @ P - P).max() < 1e-12
    for p, v in zip(ps, brute(P, ps)):
        print("SIC d=%d p=%.2f value %.14f bound %.14f difference %.1e" % (d, p, v, bound(p, d, d * d, False), v - bound(p, d, d * d, False)))

sizes = [(4, 2), (5, 2), (6, 2), (8, 2), (6, 3), (7, 3), (9, 3), (12, 3), (8, 4), (11, 4), (16, 4), (10, 5), (13, 6)]
low = {False: 9e9, True: 9e9}
for n, d in sizes:
    for real in (False, True):
        for _ in range(60):
            P = frame(n, d, real)
            for p in ps:
                gap = (formula(P, p) - bound(p, d, n, real)) / bound(p, d, n, real)
                low[real] = min(low[real], gap)
    print("n=%d d=%d smallest relative gap so far: complex %.3e real %.3e" % (n, d, low[False], low[True]), flush=True)

# real equiangular frames attain the real bound
phi = (1 + 5 ** 0.5) / 2
V = np.array([[0, 1, phi], [0, 1, -phi], [1, phi, 0], [1, -phi, 0], [phi, 0, 1], [-phi, 0, 1]]) / (1 + phi ** 2) ** 0.5
P = 0.5 * V @ V.T
for p in ps:
    print("icosahedron p=%.2f difference from the real bound %.1e, amount above the complex bound %.3e" % (p, formula(P, p) - bound(p, 3, 6, True), formula(P, p) - bound(p, 3, 6, False)))

# monotonicity used in the proof: derivative of the bound in E4, for n >= 2d
worst = {False: 9e9, True: 9e9}
for d in range(2, 200):
    for n in list(range(2 * d, 6 * d)) + [d * d * k for k in (1, 2, 5) if d * d * k >= 2 * d]:
        g = d / n
        e4 = n * g * g * (1 - g) ** 2 / (n - 1)
        base = 6 * g * (1 - g) - 12 * g * g
        dh = 2 * (d * g ** 3 + e4 - g * g) / (g * (d - 1))
        dq = 2 * (d * g ** 3 + e4) / (d * g)
        worst[False] = min(worst[False], (base + 3 * dh + dq) / g)
        worst[True] = min(worst[True], (base + 4 * dh - 0) / g + 0)
print("smallest derivative divided by gamma: complex %.4f real %.4f" % (worst[False], worst[True]))
