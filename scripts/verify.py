#!/usr/bin/env python3
"""Standalone zero-dependency exact verifier for Equal Sums of Like Powers (k, m, n)."""

from functools import reduce
from math import gcd
import re
import sys


def verify_primitive_eslp(k: int, lhs: list[int], rhs: list[int]) -> int:
    """Verifies a primitive (k, m, n) identity and returns its height H = max(lhs + rhs)."""
    assert k >= 2, f"Invalid exponent k={k}"
    assert len(lhs) >= 1 and len(rhs) >= 1, "Both sides must be non-empty"
    assert all(isinstance(x, int) and x > 0 for x in lhs + rhs), "All bases must be positive integers"
    assert set(lhs).isdisjoint(rhs), f"Common base(s) on both sides: {set(lhs) & set(rhs)}"
    g = reduce(gcd, lhs + rhs)
    assert g == 1, f"Non-primitive solution: gcd={g}"
    sl = sum(x**k for x in lhs)
    sr = sum(y**k for y in rhs)
    assert sl == sr, f"Power sum mismatch: LHS={sl} != RHS={sr} (diff={sl - sr})"
    return max(lhs + rhs)


def parse_euler_line(line: str) -> tuple[int, int, int, list[int], list[int]]:
    """Parses '(k,m,n) a1+a2*2+...=b1+... (optional comment)' format."""
    m = re.match(r"^\((\d+),\s*(\d+),\s*(\d+)\)\s+([^\(\n#]+)", line.strip())
    if not m:
        raise ValueError(f"Cannot parse identity line: {line!r}")
    k, m_exp, n_exp = int(m.group(1)), int(m.group(2)), int(m.group(3))
    lhs_str, rhs_str = m.group(4).strip().split("=")

    def parse_terms(s: str) -> list[int]:
        out: list[int] = []
        for tok in s.split("+"):
            tok = tok.strip()
            if "*" in tok:
                base_s, mult_s = tok.split("*")
                out.extend([int(base_s)] * int(mult_s))
            else:
                out.append(int(tok))
        return out

    lhs = parse_terms(lhs_str)
    rhs = parse_terms(rhs_str)
    if len(lhs) == n_exp and len(rhs) == m_exp and m_exp != n_exp:
        lhs, rhs = rhs, lhs
    assert len(lhs) == m_exp and len(rhs) == n_exp, (
        f"Term count mismatch: header=({m_exp},{n_exp}), got=({len(lhs)},{len(rhs)})"
    )
    return k, m_exp, n_exp, lhs, rhs


def main() -> int:
    if len(sys.argv) == 1:
        # Built-in sanity self-test on canonical historical + 2026 benchmark identities
        benchmarks = [
            "(5,1,4) 144=133+110+84+27",
            "(6,1,6) 32673727=31884216+21743400+17333484+16860816+14329791+10874440",
            "(8,3,5) 966+539+81=954+725+481+310+158",
            "(8,4,4) 3113+2012+1953+861=2823+2767+2557+1128",
            "(11,6,8) 182+145+132+114+56+43=175+160+158+112+110+109+102+76",
            "(12,7,7) 99+77+74+73*2+54+30=95+89+88+48+42+37+3",
            "(12,7,8) 206+204+149+104+62+28+17=202+201+189+148+110+98+52*2",
        ]
        for b in benchmarks:
            k, m_e, n_e, lhs, rhs = parse_euler_line(b)
            h = verify_primitive_eslp(k, lhs, rhs)
            print(f"[PASS] ({k},{m_e},{n_e}) H={h}: {b}")
        return 0

    total = 0
    for path in sys.argv[1:]:
        with open(path, encoding="utf-8") as f:
            for lineno, raw in enumerate(f, 1):
                s = raw.strip()
                if not s or s.startswith("#"):
                    continue
                k, m_e, n_e, lhs, rhs = parse_euler_line(s)
                h = verify_primitive_eslp(k, lhs, rhs)
                total += 1
                print(f"[PASS] {path}:{lineno} ({k},{m_e},{n_e}) H={h}")
    print(f"Verified {total} primitive identities with zero errors.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
