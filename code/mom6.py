"""Search for a unit norm tight frame whose centred even moment lies below the MANOVA one.

Y - alpha = V diag(eta) V^*, eta_k = xi_k - alpha, so tr (Y-alpha)^(2s) = tr (P diag(eta))^(2s)
with P = V^* V a rank d projection with diagonal d/n. All 2^n subsets are summed exactly.
MANOVA value: (1/gamma) phi((p(q-alpha))^(2s)) = sum over noncrossing pi of kappa_pi gamma^(2s-|pi|).
"""
import itertools
import sys
import time

import numpy as np
from scipy.optimize import minimize



def partitions(n):
    if n == 0:
        yield []
        return
    for p in partitions(n - 1):
        for i in range(len(p)):
            yield p[:i] + [p[i] + [n - 1]] + p[i + 1:]
        yield p + [[n - 1]]


def noncrossing(p):
    for a, b in itertools.permutations(p, 2):
        for i, k in itertools.combinations(a, 2):
            if any(i < j < k for j in b) and any(l > k for l in b):
                return False
    return True


NC = {r: [[len(b) for b in p] for p in partitions(r) if noncrossing(p)] for r in range(1, 9)}


def manova(alpha, gamma, r):
    m = [alpha * (1 - alpha) ** j + (1 - alpha) * (-alpha) ** j for j in range(r + 1)]
    kappa = [0.0] * (r + 1)
    for j in range(1, r + 1):
        rest = sum(np.prod([kappa[s] for s in p]) for p in NC[j] if p != [j])
        kappa[j] = m[j] - rest
    return sum(np.prod([kappa[s] for s in p]) * gamma ** (r - len(p)) for p in NC[r])


class Problem:
    def __init__(self, n, d, alpha, r, real):
        self.n, self.d, self.r, self.real = n, d, r, real
        bits = np.array(list(itertools.product((0, 1), repeat=n)), float)
        self.eta = bits - alpha
        self.w = alpha ** bits.sum(1) * (1 - alpha) ** (n - bits.sum(1))
        self.target = manova(alpha, d / n, r)

    def moment(self, P):
        """(1/d) E tr (P D)^r and its gradient in P (Hermitian)."""
        M = P[None] * self.eta[:, None, :]
        pows = [M]
        for _ in range(self.r - 2):
            pows.append(pows[-1] @ M)
        last = pows[-1]                                  # (P D)^(r-1)
        val = np.einsum("s,sij,sji->", self.w, last, M).real / self.d
        G = np.einsum("s,si,sij->ij", self.w, self.eta, last) * self.r / self.d   # D (PD)^(r-1)
        return val, (G + G.conj().T) / 2

    def unpack(self, x):
        n, d = self.n, self.d
        if self.real:
            return x.reshape(n, d)
        return x[: n * d].reshape(n, d) + 1j * x[n * d:].reshape(n, d)

    def fun(self, x, pen):
        U = self.unpack(x)
        Gi = np.linalg.inv(U.conj().T @ U)
        P = U @ Gi @ U.conj().T
        val, G = self.moment(P)
        dg = np.real(np.diag(P)) - self.d / self.n
        val += pen * np.sum(dg ** 2)
        G = G + 2 * pen * np.diag(dg)
        g = 2 * (np.eye(self.n) - P) @ G @ U @ Gi
        grad = g.real.ravel() if self.real else np.concatenate([g.real.ravel(), g.imag.ravel()])
        return val, grad

    def exact(self, U):
        """Project on the frame constraints by alternating projections, then evaluate."""
        for _ in range(4000):
            U, _ = np.linalg.qr(U)
            nrm = np.linalg.norm(U, axis=1)
            if np.max(np.abs(nrm ** 2 - self.d / self.n)) < 1e-12:
                break
            U = U / nrm[:, None] * np.sqrt(self.d / self.n)
        U, _ = np.linalg.qr(U)
        P = U @ U.conj().T
        err = np.max(np.abs(np.real(np.diag(P)) - self.d / self.n))
        return self.moment(P)[0] - self.target, err


def main(r, nmax, alphas, starts, budget):
    rng = np.random.default_rng(1)
    t0 = time.time()
    for n in range(3, nmax + 1):
        for d in range(2, n):
            for alpha in alphas:
                best = (9e9, None, None)
                for real in (True, False):
                    pr = Problem(n, d, alpha, r, real)
                    for _ in range(starts):
                        x = rng.standard_normal(n * d * (1 if real else 2))
                        for pen in (1.0, 30.0):
                            res = minimize(pr.fun, x, args=(pen,), jac=True, method="L-BFGS-B",
                                           options={"maxiter": 300})
                            x = res.x
                        exc, err = pr.exact(pr.unpack(x))
                        if err < 1e-8 and exc < best[0]:
                            best = (exc, real, exc / pr.target)
                    if time.time() - t0 > budget:
                        break
                print(f"r={r} n={n} d={d} alpha={alpha}: least excess {best[0]:+.3e} "
                      f"(relative {best[2]:+.4f}, {'real' if best[1] else 'complex'})", flush=True)
                if time.time() - t0 > budget:
                    print("time budget reached")
                    return


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), [float(a) for a in sys.argv[3].split(",")],
         int(sys.argv[4]), float(sys.argv[5]))
