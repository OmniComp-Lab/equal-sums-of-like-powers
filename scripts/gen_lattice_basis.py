#!/usr/bin/env python3
"""Generates an exact LLL-reduced kernel basis of the integer relation lattice
L_{k, bases} = { c in Z^M : sum_{i=0}^{M-1} c_i * bases[i]^k = 0 }
using exact integer Gram-Schmidt (de Weger's algorithm) so zero floating-point overflow occurs."""

from math import gcd
from functools import reduce
import sys


def exact_kernel_basis(powers: list[int]) -> list[list[int]]:
    """Constructs an exact (M-1) x M Z-basis for { c in Z^M : sum c_i * powers[i] = 0 }.
    Assumes powers[0] == 1 (or divides gcd progressively)."""
    M = len(powers)
    assert M >= 2
    # General Hermite/extended-gcd style kernel basis:
    # If powers[0] == 1, rows e_i - powers[i]*e_0 (for i=1..M-1) form an exact Z-basis!
    if powers[0] == 1:
        basis = []
        for i in range(1, M):
            row = [0] * M
            row[0] = -powers[i]
            row[i] = 1
            basis.append(row)
        return basis

    # General case via extended GCD chain:
    def ext_gcd(a: int, b: int) -> tuple[int, int, int]:
        old_r, r = a, b
        old_s, s = 1, 0
        old_t, t = 0, 1
        while r != 0:
            q = old_r // r
            old_r, r = r, old_r - q * r
            old_s, s = s, old_s - q * s
            old_t, t = t, old_t - q * t
        return old_r, old_s, old_t

    basis = []
    g = powers[0]
    comb = [1] + [0] * (M - 1)  # sum comb[j]*powers[j] == g
    for i in range(1, M):
        pi = powers[i]
        new_g, u, v = ext_gcd(g, pi)
        # Relation: (pi // new_g) * g - (g // new_g) * pi == 0
        a_mul = pi // new_g
        b_mul = -(g // new_g)
        row = [0] * M
        for j in range(i):
            row[j] = comb[j] * a_mul
        row[i] = b_mul
        basis.append(row)
        # Update comb for new_g = u * g + v * pi
        for j in range(i):
            comb[j] *= u
        comb[i] = v
        g = new_g
    return basis


def exact_integer_lll(basis: list[list[int]], num: int = 3, den: int = 4) -> list[list[int]]:
    """de Weger's exact all-integer LLL reduction (delta = num/den, e.g. 3/4 or 99/100)."""
    n = len(basis)
    m = len(basis[0])
    B = [row[:] for row in basis]

    def dot(u: list[int], v: list[int]) -> int:
        return sum(x * y for x, y in zip(u, v))

    # d[k] = det(Gram(b_0 .. b_{k-1})), with d[0] = 1; lam[i][j] = d[j+1] * mu_{i,j} (for j < i)
    d = [1] * (n + 1)
    lam = [[0] * n for _ in range(n)]

    # Initialize GS for i = 0 .. n-1
    for i in range(n):
        for j in range(i + 1):
            u = dot(B[i], B[j])
            for k in range(j):
                u = (d[k + 1] * u - lam[i][k] * lam[j][k]) // d[k]
            if j < i:
                lam[i][j] = u
            else:
                d[i + 1] = u

    def reduce_entry(k_idx: int, l_idx: int) -> None:
        if 2 * abs(lam[k_idx][l_idx]) > d[l_idx + 1]:
            # Nearest integer q = round(lam[k][l] / d[l+1])
            num_q = 2 * lam[k_idx][l_idx] + d[l_idx + 1]
            q = num_q // (2 * d[l_idx + 1])
            if q != 0:
                bk = B[k_idx]
                bl = B[l_idx]
                for c in range(m):
                    bk[c] -= q * bl[c]
                lam[k_idx][l_idx] -= q * d[l_idx + 1]
                for j in range(l_idx):
                    lam[k_idx][j] -= q * lam[l_idx][j]

    def swap_rows(k_idx: int) -> None:
        B[k_idx], B[k_idx - 1] = B[k_idx - 1], B[k_idx]
        for j in range(k_idx - 1):
            lam[k_idx][j], lam[k_idx - 1][j] = lam[k_idx - 1][j], lam[k_idx][j]
        lam_val = lam[k_idx][k_idx - 1]
        B_num = d[k_idx - 1] * d[k_idx + 1] + lam_val * lam_val
        new_dk = B_num // d[k_idx]
        for i in range(k_idx + 1, n):
            t = lam[i][k_idx]
            lam[i][k_idx] = (d[k_idx + 1] * lam[i][k_idx - 1] - lam_val * t) // d[k_idx]
            lam[i][k_idx - 1] = (new_dk * t + lam_val * lam[i][k_idx]) // d[k_idx + 1]
        d[k_idx] = new_dk

    k_idx = 1
    while k_idx < n:
        reduce_entry(k_idx, k_idx - 1)
        # Lovasz condition: delta * ||b*_{k-1}||^2 <= ||b*_k + mu_{k,k-1} b*_{k-1}||^2
        # <=> den * (d[k-1]*d[k+1] + lam[k][k-1]^2) >= num * d[k]^2
        lhs = den * (d[k_idx - 1] * d[k_idx + 1] + lam[k_idx][k_idx - 1] ** 2)
        rhs = num * (d[k_idx] ** 2)
        if lhs < rhs:
            swap_rows(k_idx)
            k_idx = max(1, k_idx - 1)
        else:
            for l_idx in range(k_idx - 2, -1, -1):
                reduce_entry(k_idx, l_idx)
            k_idx += 1
    return B


def main() -> int:
    if len(sys.argv) < 4:
        print("Usage: gen_lattice_basis.py <k> <N> <out_file> [mult_prime]", file=sys.stderr)
        return 1
    k = int(sys.argv[1])
    N = int(sys.argv[2])
    out_path = sys.argv[3]
    mult_p = int(sys.argv[4]) if len(sys.argv) >= 5 else 1

    if mult_p == 1:
        bases = list(range(1, N + 1))
    else:
        # Childers Section 3.1 trick for even k: {1} U {mult_p * j : 1 <= j <= N-1}
        bases = [1] + [mult_p * j for j in range(1, N)]

    g = reduce(gcd, [x**k for x in bases])
    powers = [(x**k) // g for x in bases]
    init_b = exact_kernel_basis(powers)
    red_b = exact_integer_lll(init_b, 99, 100)

    # Verify every row is an exact relation with tiny entries!
    max_abs = 0
    for r in red_b:
        assert sum(c * (x**k) for c, x in zip(r, bases)) == 0
        max_abs = max(max_abs, max(abs(c) for c in r))

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"{k} {len(bases)}\n")
        f.write(" ".join(str(x) for x in bases) + "\n")
        for r in red_b:
            f.write(" ".join(str(c) for c in r) + "\n")

    print(f"[LLL-INIT] k={k} M={len(bases)} (mult_p={mult_p}) -> max |entry|={max_abs}, written to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
