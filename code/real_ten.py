"""Real equiangular tight frames: orders up to nine agree, order ten does not.

Two frames of 26 vectors in R^13 come from the two Latin squares below: take the Latin
square graph on 25 cells (two cells adjacent if they share a row, a column or a symbol),
add a 26th vertex joined to nothing, and let R_kl be -1 on edges and +1 off them.  Then
R^2 = 25 I and P = (5 I + R)/10 is a projection of rank 13.

The script checks this, computes the sum N(K5) of the theorem for both frames, counts the
set partitions whose quotient is K5, and checks

    E tr (P diag xi)^r,  r <= 10,  p = 1/2,

exactly modulo 251 by summing over all set partitions of the r positions: the two frames
agree for r <= 9 and at r = 10 differ by 22 (p(1-p)/100)^5 (N1 - N2).
Needs numpy.  Runs in a few minutes on one core.
"""
import itertools

import numpy as np

MOD = 251
N = 26
SQUARES = {
    "cyclic": [[(i + j) % 5 for j in range(5)] for i in range(5)],
    "other": [[0, 1, 2, 3, 4], [1, 0, 3, 4, 2], [2, 3, 4, 0, 1], [3, 4, 1, 2, 0], [4, 2, 0, 1, 3]],
}


def seidel(square):
    assert all(sorted(row) == list(range(5)) for row in square)
    assert all(sorted(col) == list(range(5)) for col in zip(*square))
    cells = [(i, j, square[i][j]) for i in range(5) for j in range(5)]
    r = np.ones((N, N), dtype=np.int64) - np.eye(N, dtype=np.int64)
    for a, b in itertools.permutations(range(25), 2):
        if any(x == y for x, y in zip(cells[a], cells[b])):
            r[a, b] = -1
    assert np.array_equal(r, r.T) and np.array_equal(r @ r, 25 * np.eye(N, dtype=np.int64))
    return r


def sum_k5(r):
    """Sum over all maps of the five vertices of K5 of the product of R on the ten edges."""
    total = 0
    for a, b, c, d in itertools.combinations(range(N), 4):
        sign = r[a, b] * r[a, c] * r[a, d] * r[b, c] * r[b, d] * r[c, d]
        total += int(sign * (r[a] * r[b] * r[c] * r[d])[d + 1:].sum())
    return 120 * total


def partitions(length):
    def grow(prefix, top):
        if len(prefix) == length:
            yield prefix
            return
        for block in range(top + 2):
            yield from grow(prefix + [block], max(top, block))
    yield from grow([0], 0)


def quotients(length):
    """(multigraph of the closed walk, block sizes) -> number of set partitions."""
    out = {}
    for s in partitions(length):
        edges = {}
        loops = 0
        for i in range(length):
            x, y = sorted((s[i], s[(i + 1) % length]))
            if x == y:
                loops += 1
            else:
                edges[x, y] = edges.get((x, y), 0) + 1
        sizes = tuple(sorted(s.count(v) for v in range(max(s) + 1)))
        key = (tuple(sorted(edges.items())), loops, sizes)
        out[key] = out.get(key, 0) + 1
    return out


def graph_sum(edges, loops, vertices, k, memo):
    """Sum over all labellings of the product of k along the walk, modulo MOD."""
    if (edges, loops) in memo:
        return memo[edges, loops]
    scalar = pow(5, loops, MOD)
    factors = []
    for e, multiplicity in edges:
        m = np.ones((N, N), dtype=np.int64)
        for _ in range(multiplicity):
            m = m * k % MOD
        factors.append((e, m))
    left = list(range(vertices))
    while left:
        v = min(left, key=lambda u: len({w for vs, _ in factors if u in vs for w in vs} - {u}))
        mine = [f for f in factors if v in f[0]]
        factors = [f for f in factors if v not in f[0]]
        left.remove(v)
        if not mine:
            scalar = scalar * N % MOD
            continue
        assert len(mine) <= 6  # keeps every int64 contraction below overflow
        out = sorted({w for vs, _ in mine for w in vs} - {v})
        letter = {w: chr(97 + i) for i, w in enumerate(out + [v])}
        spec = ",".join("".join(letter[w] for w in vs) for vs, _ in mine)
        spec += "->" + "".join(letter[w] for w in out)
        res = np.einsum(spec, *[m for _, m in mine]) % MOD
        if out:
            factors.append((tuple(out), res))
        else:
            scalar = scalar * int(res) % MOD
    memo[edges, loops] = scalar
    return scalar


def cumulants(p, order):
    """Cumulants of a Bernoulli(p) variable modulo MOD."""
    binom = [[1]]
    kappa = [0] * (order + 1)
    for j in range(1, order + 1):
        binom.append([1] + [binom[-1][i - 1] + binom[-1][i] for i in range(1, j)] + [1])
        kappa[j] = (p - sum(binom[j - 1][i - 1] * kappa[i] * p for i in range(1, j))) % MOD
    return kappa


def main():
    frames = {name: seidel(square) for name, square in SQUARES.items()}
    sums = {name: sum_k5(r) for name, r in frames.items()}
    for name in frames:
        print("%s square: R^2 = 25 I, N(K5) = %d" % (name, sums[name]), flush=True)

    k5 = tuple(((x, y), 1) for x, y in itertools.combinations(range(5), 2))
    ten = quotients(10)
    print("set partitions of 10 with quotient K5:",
          sum(count for (edges, loops, _), count in ten.items() if edges == k5 and not loops), flush=True)

    kappa = cumulants(pow(2, -1, MOD), 10)
    memos = {name: {} for name in frames}
    for order in range(1, 11):
        values = {name: 0 for name in frames}
        for (edges, loops, sizes), count in quotients(order).items():
            weight = count
            for size in sizes:
                weight = weight * kappa[size] % MOD
            if not weight:
                continue
            for name, r in frames.items():
                k = (5 * np.eye(N, dtype=np.int64) + r) % MOD
                term = graph_sum(edges, loops, len(sizes), k, memos[name])
                values[name] = (values[name] + weight * term) % MOD
        difference = (values["cyclic"] - values["other"]) % MOD
        predicted = 0
        if order == 10:
            predicted = 22 * pow(4, -5, MOD) * (sums["cyclic"] - sums["other"]) % MOD
        assert difference == predicted
        print("r=%d cyclic %d other %d (mod %d), difference %d as predicted"
              % (order, values["cyclic"], values["other"], MOD, difference), flush=True)

    gap = 22 * abs(sums["cyclic"] - sums["other"]) / (13 * 4 ** 5 * 10 ** 10)
    print("difference of (1/13) E tr Y^10 at p = 1/2: %.6e" % gap)


if __name__ == "__main__":
    main()
