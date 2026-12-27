"""Computes every number plotted in the figures and writes figdata.tex and figdata.out."""
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from frames import (GROUP_2222, GROUP_44, SET_COMPLEX, SET_REAL, bound, harmonic, invariants, moments_brute, mu,
                    paley, primes_between, random_frame, sixth, tighten, triple_phases, weyl_heisenberg_sic)

rng = np.random.default_rng(20261226)
tex, log = [], []


def coords(name, pts, fmt="(%.6g,%.6g)"):
    tex.append(r"\def\%s{%s}" % (name, " ".join(fmt % q for q in pts)))


def say(*a):
    line = " ".join(str(x) for x in a)
    log.append(line)
    print(line, flush=True)


real16, cplx16 = harmonic(GROUP_2222, SET_REAL), harmonic(GROUP_44, SET_COMPLEX)
grid = [0.02 * k for k in range(1, 50)]


def chaos_parts(P, p):
    """The four terms a^|S| ||C_S||^2 / d of the sixth moment."""
    n, d = len(P), float(np.real(np.trace(P)))
    g, a, b = d / n, p * (1 - p), 1 - 2 * p
    A = np.abs(P) ** 2 - np.diag(np.diag(np.abs(P) ** 2))
    w = a * g * (2 - g) + b * b * g * g
    e = (A ** 2).sum(1)
    t = np.einsum("il,jl,ij->l", A, A, A)
    s0 = a * a * b * b * g ** 4
    s1 = a * float((g * g * w * w + a * (2 * w + a * g * g) * e + a * a * t).sum()) / d
    x2 = A[np.triu_indices(n, 1)]
    s2 = a * a * b * b * float((8 * g ** 4 * x2 + 26 * g * g * x2 ** 2 + 2 * x2 ** 3).sum()) / d
    s3 = 0.0
    for i, j, k in itertools.combinations(range(n), 3):
        u, v, y = A[i, j], A[j, k], A[k, i]
        z = P[i, j] * P[j, k] * P[k, i]
        s3 += 2 * g * g * (u * v + v * y + y * u) + 4 * g * (u + v + y) * z.real + 12 * z.real ** 2 + 6 * abs(z) ** 2
    return s0, s1, s2, a ** 3 * s3 / d


check_ps = (0.2, 0.5, 0.85)
brute_real, brute_cplx = moments_brute(real16, check_ps), moments_brute(cplx16, check_ps)
for j, p in enumerate(check_ps):
    for P, table in ((real16, brute_real), (cplx16, brute_cplx)):
        assert abs(sum(chaos_parts(P, p)) - table[j, 6]) < 1e-12
        assert abs(sixth(P, p) - table[j, 6]) < 1e-12
say("identity and chaos parts agree with all subsets for both frames of 16 vectors")

# the four chaos terms
parts = [chaos_parts(cplx16, p) for p in grid]
for s, name in enumerate(("chaosA", "chaosB", "chaosC", "chaosD")):
    coords(name, [(p, 1000 * parts[i][s]) for i, p in enumerate(grid)])

# excess over MANOVA at d = 6, n = 16
rand16 = random_frame(16, 6, rng)
g = 6 / 16
for name, f in (("exReal", lambda p: sixth(real16, p)), ("exCplx", lambda p: sixth(cplx16, p)),
                ("exBound", lambda p: bound(p, 6, 16)), ("exRand", lambda p: sixth(rand16, p))):
    coords(name, [(p, 1000 * (f(p) - mu(6, p, g))) for p in grid])

# orders 4, 5, 6: excess over MANOVA of the real frame of 16 vectors
table = moments_brute(real16, [0.05 * k for k in range(1, 20)])
for r, name in ((2, "ordB"), (3, "ordC"), (4, "ordD"), (5, "ordE"), (6, "ordF")):
    pts = [(0.05 * (k + 1), 1000 * (table[k, r] - mu(r, 0.05 * (k + 1), g))) for k in range(19)]
    coords(name, pts)
    say("order", r, "largest excess over MANOVA of the real frame of 16 vectors:", max(y for _, y in pts) / 1000)

# phases of the triple products
skew8, sic3 = paley(7), weyl_heisenberg_sic(3)
for name, P in (("phReal", real16), ("phCplx", cplx16), ("phSkew", skew8), ("phSic", sic3)):
    ph = triple_phases(P)
    deg = np.round(np.degrees(ph), 6) % 360
    values, counts = np.unique(deg, return_counts=True)
    say(name, "phases (degrees):", values.tolist(), "shares:", np.round(counts / len(ph), 4).tolist())
    tex.append(r"\def\%s{%s}" % (name, ",".join("%.4g/%.4f" % (v, c / len(ph)) for v, c in zip(values, counts))))

# random tight frames of 9 vectors in C^3 against the bound
gaps = np.array([(sixth(random_frame(9, 3, rng), 0.5) - bound(0.5, 3, 9)) / bound(0.5, 3, 9) for _ in range(3000)])
say("9 vectors in C^3, 3000 random tight frames: smallest relative gap", gaps.min(), "median", np.median(gaps))
assert gaps.min() > 0 and abs(sixth(sic3, 0.5) - bound(0.5, 3, 9)) < 1e-15
hist, edges = np.histogram(gaps, bins=30, range=(0, float(np.quantile(gaps, 0.995))))
coords("histNine", [(100 * edges[i], hist[i]) for i in range(30)] + [(100 * edges[30], 0)])


def descend(n, d, p, real=False, steps=4000, seed=0):
    """Gradient descent of the sixth moment over tight frames; returns the values along the way."""
    r = np.random.default_rng(seed)
    U = r.standard_normal((n, d)) + (0 if real else 1j * r.standard_normal((n, d)))
    U = tighten(U)
    g, a, b = d / n, p * (1 - p), 1 - 2 * p

    def value(U):
        return sixth(U @ U.conj().T, p)

    def gradient(U):
        P = U @ U.conj().T
        A = np.abs(P) ** 2 - np.diag(np.diag(np.abs(P) ** 2))
        H = np.abs(P) ** 2
        Q = P * P
        G = (g * (6 * a - 18 * a * g + 15 * b * b * g) * 4 * A * P + a * (18 * (H @ H) * P + 6 * (Q @ Q) * P.conj())
             + b * b * 6 * A * A * P)
        G = G - np.diag(np.diag(G))
        out = a * a * (G @ U) / d
        return out.real if real else out

    values, step, v = [], 1.0, value(U)
    for _ in range(steps):
        values.append(v)
        D = gradient(U)
        while step > 1e-9:
            V = tighten(U - step * D, rounds=400, tol=1e-13)
            w = value(V)
            if w < v:
                break
            step /= 2
        else:
            break
        U, v, step = V, w, step * 1.5
    values.append(v)
    return values


for name, (d, n) in (("desA", (2, 4)), ("desB", (3, 9)), ("desC", (4, 8))):
    target = bound(0.5, d, n)
    best = None
    for seed in range(4):
        values = descend(n, d, 0.5, seed=seed, steps=1500)
        rel = (values[-1] - target) / target
        say("descent", n, "vectors in C^%d" % d, "seed", seed, "steps", len(values), "final relative gap", rel)
        assert rel > -1e-9
        if best is None or rel < best[0]:
            best = (rel, values)
    values = best[1]
    pick = sorted(set(np.unique(np.round(np.logspace(0, np.log10(len(values)), 60)).astype(int)) - 1))
    coords(name, [(i + 1, max((values[i] - target) / target, 1e-14)) for i in pick])

# the excess of the attaining families over MANOVA against n
coords("famSkew", [(q + 1, sixth(paley(q), 0.5) - mu(6, 0.5, 0.5)) for q in primes_between(3, 200, 3)])
coords("famReal", [(q + 1, sixth(paley(q), 0.5) - mu(6, 0.5, 0.5)) for q in primes_between(5, 200, 1)])
coords("famSic", [(d * d, bound(0.5, d, d * d) - mu(6, 0.5, 1 / d)) for d in range(2, 15)])
for q in primes_between(3, 100, 3):
    assert abs(sixth(paley(q), 0.3) - bound(0.3, (q + 1) // 2, q + 1)) < 1e-12
for q in primes_between(5, 100, 1):
    assert abs(sixth(paley(q), 0.3) - bound(0.3, (q + 1) // 2, q + 1, real=True)) < 1e-12
say("Paley frames attain the complex bound (q = 3 mod 4) and the real bound (q = 1 mod 4) for q < 100")

# the quantity whose positivity the proof uses
for d, name in ((2, "derA"), (3, "derB"), (4, "derC"), (10, "derD")):
    coords(name, [(x, 6 - 10 * x - 6 * (1 - x) / (d - 1) + (1 - x) ** 2 * (6 * d / (d - 1) + 2) / (d - x))
                  for x in np.linspace(0.02, 0.8, 79)])

# spectra of the Hadamard square
for name, P in (("spReal", real16), ("spCplx", cplx16), ("spSkew", paley(7)), ("spSic", sic3)):
    ev = np.sort(np.linalg.eigvalsh(P * P))[::-1]
    say(name, "eigenvalues of the Hadamard square times n:", np.round(len(P) * ev, 4).tolist())
    coords(name, [(i + 1, len(P) * max(x, 0)) for i, x in enumerate(ev)])

# representation numbers of the two difference sets
for name, mods, D in (("repReal", GROUP_2222, SET_REAL), ("repCplx", GROUP_44, SET_COMPLEX)):
    el = list(itertools.product(*[range(m) for m in mods]))
    r = {x: 0 for x in el}
    for x in D:
        for y in D:
            r[tuple((u + v) % m for u, v, m in zip(x, y, mods))] += 1
    values = sorted(r.values(), reverse=True)
    say(name, "representation numbers:", values, "sum of squares", sum(v * v for v in values), "sum of cubes", sum(v ** 3 for v in values))
    coords(name, [(i + 1, v) for i, v in enumerate(values)])

# beyond gamma = 1/2: descent against the complement of an equiangular frame
for name, (d, n, q_d, q_mods) in (("beyA", (4, 7, ((1,), (2,), (4,)), (7,))), ("beyB", (6, 9, None, None))):
    if q_d is not None:
        P0 = np.eye(n) - harmonic(q_mods, q_d)
    else:
        P0 = np.eye(n) - weyl_heisenberg_sic(3)
    ref = sixth(P0, 0.5)
    ends = []
    for seed in range(6):
        values = descend(n, d, 0.5, seed=seed, steps=800)
        ends.append((values[-1] - ref) / ref)
    say("gamma > 1/2:", n, "vectors in C^%d" % d, "final gaps to the complement frame:", ["%.3e" % x for x in ends])
    coords(name, [(i + 1, x) for i, x in enumerate(sorted(ends))])

here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "..", "figdata.tex"), "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(tex) + "\n")
with open(os.path.join(here, "..", "data", "figdata.out"), "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(log) + "\n")
