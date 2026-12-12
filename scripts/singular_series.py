#!/usr/bin/env python3
"""Computes stabilized local p-adic densities, converged singular series S^*_{p<=20000}(k, m, n),
and exact continuous Archimedean singular integrals J_{k,m,n} for Equal Sums of Like Powers."""

from collections import Counter
import cmath
import math


def _sieve_primes(p_max: int) -> list[int]:
    if p_max < 2:
        return []
    is_p = bytearray(b"\x01") * (p_max + 1)
    is_p[0] = 0
    is_p[1] = 0
    for d in range(2, int(math.isqrt(p_max)) + 1):
        if is_p[d]:
            is_p[d * d : p_max + 1 : d] = b"\x00" * (((p_max - d * d) // d) + 1)
    return [p for p in range(2, p_max + 1) if is_p[p]]


def _primitive_root(p: int) -> int:
    phi = p - 1
    factors: list[int] = []
    n = phi
    d = 2
    while d * d <= n:
        if n % d == 0:
            factors.append(d)
            while n % d == 0:
                n //= d
        d += 1 if d == 2 else 2
    if n > 1:
        factors.append(n)
    for g in range(2, p):
        if all(pow(g, phi // q, p) != 1 for q in factors):
            return g
    raise ValueError(f"No primitive root for p={p}")


def _legendre_quad(n: int = 48) -> tuple[list[float], list[float]]:
    xs: list[float] = []
    ws: list[float] = []
    for i in range(1, n + 1):
        x = math.cos(math.pi * (i - 0.25) / (n + 0.5))
        dp = 1.0
        for _ in range(15):
            p0, p1 = 1.0, x
            for j in range(2, n + 1):
                p0, p1 = p1, ((2 * j - 1) * x * p1 - (j - 1) * p0) / j
            dp = n * (x * p1 - p0) / (x * x - 1.0)
            x -= p1 / dp
        xs.append(x)
        ws.append(2.0 / ((1.0 - x * x) * dp * dp))
    return xs, ws


def _build_steepest_descent_nodes() -> tuple[list[float], list[float]]:
    gl_x, gl_w = _legendre_quad(48)
    s_nodes: list[float] = []
    s_weights: list[float] = []
    for u, w in zip(gl_x, gl_w):
        if 1.0 - u < 1e-15:
            continue
        s = 12.0 * (1.0 + u) / (1.0 - u)
        if s > 700.0:
            continue
        ds = 24.0 / ((1.0 - u) ** 2)
        s_nodes.append(s)
        s_weights.append(w * ds * math.exp(-s))
    return s_nodes, s_weights


_SD_NODES, _SD_WEIGHTS = _build_steepest_descent_nodes()
_PRIME_CACHE: dict[int, list[int]] = {}
_SINGULAR_CACHE: dict[tuple[int, int, int, int], tuple[float, list[tuple[int, float]]]] = {}


def poly_mul_mod(c1: Counter, c2: Counter, q: int) -> Counter:
    out: Counter = Counter()
    for r1, v1 in c1.items():
        for r2, v2 in c2.items():
            out[(r1 + r2) % q] += v1 * v2
    return out


def poly_pow_mod(c: Counter, exp: int, q: int) -> Counter:
    res: Counter = Counter({0: 1})
    base = Counter(c)
    e = exp
    while e > 0:
        if e & 1:
            res = poly_mul_mod(res, base, q)
        e >>= 1
        if e > 0:
            base = poly_mul_mod(base, base, q)
    return res


def _vp(n: int, p: int) -> int:
    v = 0
    while n % p == 0:
        n //= p
        v += 1
    return v


def local_density_factor(k: int, m: int, n: int, p: int) -> float:
    """Computes stabilized primitive p-adic density factor sigma_p^*(k, m, n)."""
    T = m + n
    if p > 97 and k % p != 0:
        g = math.gcd(k, p - 1)
        denom = float(p ** (T - 1))
        if g == 1:
            return 1.0 - 1.0 / denom
        if g == 2:
            if T % 2 == 1:
                return 1.0 - 1.0 / denom
            sign = 1.0 if (p % 4 == 1) else ((-1.0) ** ((m - n) // 2))
            acc = (p - 1) * sign * float(p ** (T // 2))
            return 1.0 + (acc / p - 1.0) / denom
        r = _primitive_root(p)
        s = (p - 1) // g
        step = pow(r, g, p)
        subgrp: list[int] = []
        cur = 1
        for _ in range(s):
            subgrp.append(cur)
            cur = (cur * step) % p
        two_pi_over_p = 2.0 * math.pi / p
        acc = 0.0
        coset_mul = 1
        for _ in range(g):
            gsum = 1.0 + 0.0j
            for h in subgrp:
                ang = two_pi_over_p * ((coset_mul * h) % p)
                gsum += g * complex(math.cos(ang), math.sin(ang))
            acc += s * ((gsum ** m) * (gsum.conjugate() ** n)).real
            coset_mul = (coset_mul * r) % p
        return 1.0 + (acc / p - 1.0) / denom

    if p == 2 and k % 2 == 0:
        a = max(5, _vp(k, 2) + 2)
    elif p == 3 and k % 3 == 0:
        a = max(3, _vp(k, 3) + 1)
    elif k % p == 0:
        a = _vp(k, p) + 1
    else:
        a = 1
    q = p ** a

    cnt_all = Counter(pow(x, k, q) for x in range(q))
    cnt_mult_p = Counter(pow(x, k, q) for x in range(0, q, p))

    lhs_all = poly_pow_mod(cnt_all, m, q)
    rhs_all = poly_pow_mod(cnt_all, n, q)
    tot_sols = sum(lhs_all[r] * rhs_all[r] for r in range(q))

    lhs_mult = poly_pow_mod(cnt_mult_p, m, q)
    rhs_mult = poly_pow_mod(cnt_mult_p, n, q)
    imprim_sols = sum(lhs_mult[r] * rhs_mult[r] for r in range(q))

    prim_sols = tot_sols - imprim_sols
    return prim_sols / float(q ** (T - 1))


def singular_series(k: int, m: int, n: int, p_max: int = 20000) -> tuple[float, list[tuple[int, float]]]:
    key = (k, 1, m + n - 1, p_max) if (k % 2 == 1) else (k, min(m, n), max(m, n), p_max)
    if key in _SINGULAR_CACHE:
        val, notable = _SINGULAR_CACHE[key]
        return val, list(notable)

    primes = _PRIME_CACHE.get(p_max)
    if primes is None:
        primes = _sieve_primes(p_max)
        _PRIME_CACHE[p_max] = primes

    prod_val = 1.0
    notable: list[tuple[int, float]] = []
    for p in primes:
        sp = local_density_factor(k, m, n, p)
        prod_val *= sp
        if abs(sp - 1.0) > 0.05:
            notable.append((p, sp))
    _SINGULAR_CACHE[key] = (prod_val, notable)
    return prod_val, list(notable)


def _oscillatory_integral_k(k: int, beta: float) -> complex:
    """Evaluates int_0^1 exp(2*pi*i*beta*u^k) du to ~15 digits via power series / steepest descent."""
    if beta == 0.0:
        return 1.0 + 0.0j
    X = 2.0 * math.pi * abs(beta)
    a = 1.0 / k
    if X <= 3.5:
        term = 1.0 + 0.0j
        tot = 1.0 + 0.0j
        iX = 1j * X
        for j in range(1, 55):
            term *= iX / j
            add = term / (k * j + 1)
            tot += add
            if abs(add) < 1e-17:
                break
        res = tot
    else:
        lead = cmath.exp(1j * math.pi * a / 2.0) * math.gamma(a) / (k * (X ** a))
        acc = 0.0 + 0.0j
        invX = 1.0 / X
        am1 = a - 1.0
        for s, w in zip(_SD_NODES, _SD_WEIGHTS):
            acc += w * ((1.0 + 1j * s * invX) ** am1)
        tail = 1j * cmath.exp(1j * X) / (k * X) * acc
        res = lead - tail
    return res if beta > 0.0 else res.conjugate()


def _zeta_tail(s: float, n_cut: int) -> float:
    """Euler-Maclaurin evaluation of sum_{l = n_cut + 1}^infty l^{-s} for s > 1."""
    inv_n = 1.0 / n_cut
    ns = n_cut ** (-s)
    val = (n_cut * ns) / (s - 1.0) - 0.5 * ns
    val += (1.0 / 12.0) * s * ns * inv_n
    val -= (1.0 / 720.0) * s * (s + 1.0) * (s + 2.0) * ns * (inv_n ** 3)
    val += (1.0 / 30240.0) * s * (s + 1.0) * (s + 2.0) * (s + 3.0) * (s + 4.0) * ns * (inv_n ** 5)
    return val


def archimedean_factor(k: int, m: int, n: int, n_modes: int = 3000) -> tuple[str, float]:
    """Returns ('ln(H)', J_crit) if m+n == k, or ('H^d', J_supercrit) if m+n > k (exact continuous)."""
    T = m + n
    if T == k:
        cm = (math.gamma(1.0 / k) / k) ** m / math.gamma(m / k)
        cn = (math.gamma(1.0 / k) / k) ** n / math.gamma(n / k)
        return "ln(H)", k * cm * cn
    assert T > k, "Subcritical m + n < k has decaying integral"
    if min(m, n) == 1:
        hi = max(m, n)
        c_hi = (math.gamma(1.0 / k) / k) ** hi / math.gamma(hi / k)
        return f"H^{T - k}", c_hi / float(hi + 1 - k)

    # Exact Poisson Fourier series of Z = sum_{i=1}^m U_i^k - sum_{j=1}^n V_j^k on [-n, m]
    period = max(m, n) + 1.37
    tot = 1.0
    for ell in range(1, n_modes + 1):
        phi = _oscillatory_integral_k(k, ell / period)
        tot += 2.0 * ((phi ** m) * (phi.conjugate() ** n)).real

    c0_mod = math.gamma(1.0 / k) / (k * ((2.0 * math.pi) ** (1.0 / k)))
    c_main = 2.0 * (c0_mod ** T) * math.cos((m - n) * math.pi / (2.0 * k)) * (period ** (T / k))
    tot += c_main * _zeta_tail(T / k, n_modes)

    s2 = (T - 2) / k + 2.0
    c_sec = (
        2.0
        * m
        * n
        * (c0_mod ** (T - 2))
        * math.cos((m - n) * math.pi / (2.0 * k))
        / ((2.0 * math.pi * k) ** 2)
        * (period ** s2)
    )
    tot += c_sec * _zeta_tail(s2, n_modes)
    return f"H^{T - k}", tot / period


def expected_solutions(k: int, m: int, n: int, H: int, p_max: int = 20000) -> dict:
    s_val, notable = singular_series(k, m, n, p_max=p_max)
    mode, arch = archimedean_factor(k, m, n)
    sym = 2 if m == n else 1
    denom = math.factorial(m) * math.factorial(n) * sym
    scale = math.log(H) if m + n == k else float(H ** (m + n - k))
    exp_n = s_val * arch / denom * scale
    return {
        "k": k,
        "m": m,
        "n": n,
        "H": H,
        "mode": mode,
        "S_local": s_val,
        "archimedean": arch,
        "expected": exp_n,
        "notable_primes": notable[:6],
    }


def main() -> int:
    targets = [
        (7, 4, 4, 7000),
        (8, 4, 4, 11677),
        (8, 3, 5, 3500),
        (8, 2, 6, 3500),
        (8, 1, 7, 3500),
        (9, 5, 5, 500),
        (9, 4, 6, 500),
        (9, 3, 7, 500),
        (9, 2, 8, 500),
        (9, 1, 9, 500),
        (11, 7, 7, 140),
        (12, 7, 7, 150),
        (13, 8, 8, 100),
    ]
    print(f"{'(k,m,n)':<10} {'H':>7} {'Scaling':<8} {'S_p<=20k':>9} {'Arch':>8} {'E[N*(H)]':>10}  Notable p: sigma_p")
    print("-" * 88)
    for k, m, n, H in targets:
        r = expected_solutions(k, m, n, H, p_max=20000)
        p_str = ", ".join(f"p={p}:{sp:.2f}" for p, sp in r["notable_primes"])
        print(
            f"({k},{m},{n}){'':<3} {H:>7d} {r['mode']:<8} {r['S_local']:>9.3f} "
            f"{r['archimedean']:>8.3f} {r['expected']:>10.4f}  {p_str}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
