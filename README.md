# Exhaustive Searches and New Primitive Identities for Equal Sums of Like Powers

Companion C++20 / CUDA source code, verification scripts, production search logs, and verified identity tables for the paper:

> **G. Cao**, *Exhaustive Searches and New Primitive Identities for Equal Sums of Like Powers*  
> ORCID: [0009-0004-9259-835X](https://orcid.org/0009-0004-9259-835X)  
> Repository: <https://github.com/OmniComp-Lab/equal-sums-of-like-powers>  
> Manuscript: [`paper/main.pdf`](paper/main.pdf) ([`paper/main.tex`](paper/main.tex), [`paper/appendix_identities.tex`](paper/appendix_identities.tex))

---

## Overview

For integers $k \ge 4$ and $1 \le m \le n$, this repository studies primitive positive integer solutions to
$$x_1^k + \dots + x_m^k = y_1^k + \dots + y_n^k, \qquad \gcd(x_1,\dots,x_m,y_1,\dots,y_n) = 1, \qquad \{x_1,\dots,x_m\} \cap \{y_1,\dots,y_n\} = \emptyset.$$

1. **Segmented CPU / CUDA Meet-in-the-Middle Search (`include/fermat_sig.hpp`, `include/mitm_engine.hpp`, `cuda/cuda_eslp.cu`)**:
   - Partitions $[1, H]$ by divisibility modulo $\{0, 1\}$-valued Fermat prime-power moduli $q_j = p_j^{e_j}$ so that, in a single pass over each conservation class, every unordered Side-2 $s_2$-tuple ($s_2 = \lceil(m+n)/2\rceil$) is built at most once across all target partitions $(m, T-m)$ simultaneously (using self-collision sweeps when $m = n$).
   - Transfers the $d = \lfloor(m+n)/2\rfloor - m$ largest right-hand bases $y_1 \ge \dots \ge y_d$ onto Side 1 inside the exact narrow interval $y_t \in \bigl[(S_t/(n-t+1))^{1/k}, S_t^{1/k}\bigr)$ for $1 \le t \le d$, where $S_t = \sum_{i=1}^m x_i^k - \sum_{j=1}^{t-1} y_j^k$.
   - Tracks hash-table and match-buffer saturation via atomic `overflow_flag` bits that trigger coprime minimal-GCD slice-prime refinement (`P_slice` doubling and class restart from slice `0`), with persistent per-class checkpoints.
2. **All-Integer Kernel Basis & Weighted `DeepLLL` Descent (`scripts/gen_lattice_basis.py`, `src/deeplll_descent.cpp`)**:
   - Constructs an exact $\mathbb{Z}$-basis $B_0 \in \mathbb{Z}^{(N-1)\times N}$ of the relation lattice $L_{k,N} = \{\vec{c} \in \mathbb{Z}^N : \sum_{x=1}^N c_x x^k = 0\}$ via all-integer de Weger LLL reduction ($12 \le k \le 16$).
   - Applies multi-threaded Schnorr–Euchner `DeepLLL` under randomized diagonal weights, sparse dual-sign greedy descent, and tie-pool combination, yielding `417` previously unrecorded primitive identities (`409` across `86` new $(k, m, n)$ types; minimal-height representatives in `results/novel_primitive_identities.txt`).
3. **Exact 256-Bit Verification & Hardy–Littlewood Singular Series (`include/u256.hpp`, `include/eslp_verify.hpp`, `scripts/verify.py`, `scripts/singular_series.py`)**:
   - All candidate identities are checked in exact 256-bit unsigned integer arithmetic (`u256`) and independently verified in Python arbitrary-precision arithmetic (`scripts/verify.py`).
   - `scripts/singular_series.py` evaluates stabilized local $p$-adic densities $\sigma_p^*(k, m, n)$ up to $p \le 20{,}000$ together with exact continuous Archimedean singular integrals $\mathcal{J}_{k,m,n}$ (`results/singular_series_table.txt`).

---

## Repository Structure

- `include/` — Header-only 256-bit arithmetic (`u256.hpp`), canonicalization & verifier (`eslp_verify.hpp`), Fermat conservation-class scheduler (`fermat_sig.hpp`), and multi-threaded CPU MITM engine (`mitm_engine.hpp`).
- `cuda/cuda_eslp.cu` — Segmented 256-bit CUDA meet-in-the-middle engine (`sm_89`).
- `src/` — Command-line CPU MITM search (`eslp_cli.cpp`), weighted `DeepLLL` + sparse dual-sign descent (`deeplll_descent.cpp`), and auxiliary subpool hunter (`fast_hunter.cpp`).
- `tests/test_exactness.cpp` — Automated `u256` limb-boundary tests, forced slice-overflow cross-checks against naive enumeration, and historical solution reproduction.
- `scripts/` — Standalone identity verifier (`verify.py`), exact de Weger kernel-basis generator (`gen_lattice_basis.py`), singular-series & Archimedean evaluator (`singular_series.py`), and cloud execution scripts (`run_l20_cloud.sh`, `run_lattice_cloud.sh`).
- `results/` — Minimal-height representatives for all 86 new $(k,m,n)$ types (`novel_primitive_identities.txt`), singular-series table (`singular_series_table.txt`), seed file (`known_seeds_k11_16.txt`), and production NVIDIA L20 logs, checkpoints, and solution pools (`l20_sync/results/`).
- `paper/` — AMS `amsart` LaTeX manuscript (`main.tex`, `appendix_identities.tex`) and compiled PDF (`main.pdf`).

---

## Quick Start (macOS / Linux CPU)

Requirements: a C++20 compiler (`clang++` or `g++`) and Python 3.9+ (standard library only).

```bash
# Build all C++20 CPU binaries (eslp_cli, fast_hunter, deeplll_descent, test_exactness)
make all

# Run full automated test suite (~11 s): u256 limb/mod boundaries, 27 forced slice-overflow
# retries vs. naive enumeration, CLI validation, verify.py (all 86 new identities),
# gen_lattice_basis.py, and singular_series.py
make test

# Unified 5-vs-5 CPU exhaustive search of (9,1,9)..(9,4,6) up to H = 110 (~8 s on multi-core CPU);
# recovers Ekl's H = 90 and Meyrignac's H = 108 primitive (9,4,6) identities
./bin/eslp_cli -k 9 -m 4 -n 6 -H 110 --all-T --out results/local_k9.txt
python3 scripts/verify.py results/local_k9.txt

# Generate an exact de Weger kernel basis for k = 16, N = 64 and run weighted DeepLLL descent (~2 s)
mkdir -p basis_cache
python3 scripts/gen_lattice_basis.py 16 64 basis_cache/basis_16_64.txt
./bin/deeplll_descent --basis basis_cache/basis_16_64.txt --runs 200 --starts 80 --threads 4 \
    --pool results/local_lattice_pool.txt --out results/local_lattice_out.txt \
    --records results/local_lattice_records.txt --seed 20261211
python3 scripts/verify.py results/local_lattice_pool.txt

# Verify all 86 new minimal-height primitive identities (12 <= k <= 16) and all pooled solutions
python3 scripts/verify.py results/novel_primitive_identities.txt results/l20_sync/results/pool_k*.txt

# Recompute converged singular series S^*_{p<=20000} and heuristic expectations (Table 4)
python3 scripts/singular_series.py
```

## GPU Reproduction (NVIDIA L20 48 GiB, CUDA 12.x)

```bash
chmod +x scripts/run_l20_cloud.sh scripts/run_lattice_cloud.sh
./scripts/run_l20_cloud.sh
./scripts/run_lattice_cloud.sh
```

## License

Released under the [MIT License](LICENSE).
