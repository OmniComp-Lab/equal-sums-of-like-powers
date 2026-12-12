#!/usr/bin/env bash
# Continuous 12-thread Ellipsoidal DeepLLL + Greedy Descent + Pool Combination Hunter
# Leaves 4 vCPUs free on L20 (16 vCPU total) so cuda_eslp runs at 100% GPU without jitter.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p bin results basis_cache

echo "[$(date -u +%FT%TZ)] Compiling deeplll_descent..." | tee -a results/lattice_hunter.log
${CXX:-c++} -std=c++20 -O3 -march=native -pthread -Iinclude src/deeplll_descent.cpp -o bin/deeplll_descent

echo "[$(date -u +%FT%TZ)] Pre-computing exact de Weger LLL kernel bases..." | tee -a results/lattice_hunter.log
for spec in \
    "16 58" "16 64" "16 72" "16 82" "16 92" \
    "15 56" "15 66" "15 76" "15 88" \
    "14 54" "14 64" "14 76" "14 88" \
    "13 52" "13 64" "13 76" \
    "12 52" "12 64" "12 76"
do
    set -- $spec
    K=$1; N=$2
    BFILE="basis_cache/basis_${K}_${N}.txt"
    if [ ! -s "$BFILE" ]; then
        python3 scripts/gen_lattice_basis.py "$K" "$N" "$BFILE" >> results/lattice_hunter.log 2>&1
    fi
done

for pass in $(seq 1 20); do
    BASE_SEED=$((20261211 + pass * 100000))
    echo "[$(date -u +%FT%TZ)] === LATTICE HUNTER PASS $pass (seed=$BASE_SEED) ===" | tee -a results/lattice_hunter.log

    # Priority 1: k = 16 (untouched at N < 100; derived (16,5)=30, weak (16,6)=31, flat (16,8..10)=22)
    for N in 58 64 72 82 92; do
        ./bin/deeplll_descent \
            --basis "basis_cache/basis_16_${N}.txt" \
            --seeds results/known_seeds_k11_16.txt \
            --pool results/pool_k16.txt \
            --out results/lattice_solutions.txt \
            --records results/world_records_new.txt \
            --runs 1000 --starts 280 --threads 12 --seed $((BASE_SEED + N)) \
            >> results/lattice_hunter.log 2>&1
    done
    ./bin/deeplll_descent --combine-only 16 \
        --seeds results/known_seeds_k11_16.txt --pool results/pool_k16.txt \
        --out results/lattice_solutions.txt --records results/world_records_new.txt \
        --threads 12 --seed $((BASE_SEED + 999)) >> results/lattice_hunter.log 2>&1

    # Priority 2: k = 15 (untouched since 2005; derived (15,5)=20, flat (15,7..8)=14)
    for N in 56 66 76 88; do
        ./bin/deeplll_descent \
            --basis "basis_cache/basis_15_${N}.txt" \
            --seeds results/known_seeds_k11_16.txt \
            --pool results/pool_k15.txt \
            --out results/lattice_solutions.txt \
            --records results/world_records_new.txt \
            --runs 1000 --starts 280 --threads 12 --seed $((BASE_SEED + 1000 + N)) \
            >> results/lattice_hunter.log 2>&1
    done
    ./bin/deeplll_descent --combine-only 15 \
        --seeds results/known_seeds_k11_16.txt --pool results/pool_k15.txt \
        --out results/lattice_solutions.txt --records results/world_records_new.txt \
        --threads 12 --seed $((BASE_SEED + 1999)) >> results/lattice_hunter.log 2>&1

    # Priority 3: k = 14 (untouched since 2005)
    for N in 54 64 76 88; do
        ./bin/deeplll_descent \
            --basis "basis_cache/basis_14_${N}.txt" \
            --seeds results/known_seeds_k11_16.txt \
            --pool results/pool_k14.txt \
            --out results/lattice_solutions.txt \
            --records results/world_records_new.txt \
            --runs 1000 --starts 280 --threads 12 --seed $((BASE_SEED + 2000 + N)) \
            >> results/lattice_hunter.log 2>&1
    done
    ./bin/deeplll_descent --combine-only 14 \
        --seeds results/known_seeds_k11_16.txt --pool results/pool_k14.txt \
        --out results/lattice_solutions.txt --records results/world_records_new.txt \
        --threads 12 --seed $((BASE_SEED + 2999)) >> results/lattice_hunter.log 2>&1

    # Priority 4: k = 13 & k = 12 (open (13,8,8), (13,7,9), (12,6,8..10) + small-m records)
    for K in 13 12; do
        for N in 52 64 76; do
            ./bin/deeplll_descent \
                --basis "basis_cache/basis_${K}_${N}.txt" \
                --seeds results/known_seeds_k11_16.txt \
                --pool "results/pool_k${K}.txt" \
                --out results/lattice_solutions.txt \
                --records results/world_records_new.txt \
                --runs 1000 --starts 280 --threads 12 --seed $((BASE_SEED + K * 300 + N)) \
                >> results/lattice_hunter.log 2>&1
        done
        ./bin/deeplll_descent --combine-only "$K" \
            --seeds results/known_seeds_k11_16.txt --pool "results/pool_k${K}.txt" \
            --out results/lattice_solutions.txt --records results/world_records_new.txt \
            --threads 12 --seed $((BASE_SEED + K * 300 + 99)) >> results/lattice_hunter.log 2>&1
    done
done
