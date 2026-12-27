"""At p = 1/2 the sixth moment of a 16 x 6 harmonic frame with fourth roots of unity is an exact rational."""
import itertools
from collections import Counter
from fractions import Fraction

import numpy as np


def difference_set(mods):
    el = list(itertools.product(*[range(m) for m in mods]))
    for D in itertools.combinations(el, 6):
        diff = Counter(tuple((x - y) % m for x, y, m in zip(g, h, mods)) for g in D for h in D if g != h)
        if len(diff) == 15 and set(diff.values()) == {2}:
            yield el, D


def gram(el, D, mods):
    # 16 P has Gaussian integer entries when every m divides 4
    units = (1, 1j, -1, -1j)
    chi = np.array([[units[sum(k[i] * g[i] * (4 // mods[i]) for i in range(len(mods))) % 4] for g in D] for k in el])
    return chi @ chi.conj().T


def moment_half(Q):
    bits = ((np.arange(2 ** 16)[:, None] >> np.arange(16)) & 1)
    signs = 2.0 * bits - 1.0
    total = 0
    for start in range(0, 2 ** 16, 2048):
        M = Q[None] * signs[start:start + 2048, None, :]
        M3 = M @ M @ M
        tr = np.einsum("sij,sji->s", M3, M3)
        assert np.abs(tr.imag).max() == 0 and np.array_equal(tr.real, np.round(tr.real))
        total += sum(int(x) for x in tr.real)
    return Fraction(total, 2 ** 16 * 16 ** 6 * 2 ** 6 * 6)


for name, mods in (("Z2^4", (2, 2, 2, 2)), ("Z4xZ4", (4, 4))):
    seen = {}
    for el, D in difference_set(mods):
        Q = gram(el, D, mods)
        assert np.array_equal(Q @ Q, 16 * Q)
        key = sum(int((Q[i, j] * Q[j, k] * Q[k, i]).real) ** 2 for i, j, k in itertools.combinations(range(16), 3)) // 64
        if key not in seen:
            seen[key] = D
        if len(seen) == (1 if name == "Z2^4" else 2):
            break
    for key, D in sorted(seen.items()):
        print(name, "D =", D, " sum of cos^2 =", key, " sixth moment about 1/2 =", moment_half(gram(el, D, mods)))
