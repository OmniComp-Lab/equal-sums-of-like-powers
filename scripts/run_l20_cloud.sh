#!/usr/bin/env bash
# Turnkey deployment & execution script for NVIDIA L20 48GB GPU (Ada Lovelace sm_89)
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p bin results

echo "=== [1/4] Compiling CUDA Segmented MITM Engine (sm_89 for NVIDIA L20) ==="
nvcc -std=c++17 -O3 -arch=sm_89 -Iinclude cuda/cuda_eslp.cu -o bin/cuda_eslp

echo "=== [2/4] Smoke-testing GPU against historical Childers (12,7,7) H<=100 ==="
rm -f results/smoke_ckpt.txt results/smoke_out.txt
./bin/cuda_eslp -k 12 -m 7 -n 7 -H 100 --table-bits 24 \
    --out results/smoke_out.txt --ckpt results/smoke_ckpt.txt
python3 scripts/verify.py results/smoke_out.txt

echo "=== [3/4] Running all 6 production exhaustive censuses from Table 1 (32 GiB table, --table-bits 31) ==="
# 1. Theorem 1.1: Unified critical 8th-power census (8,1,7), (8,2,6), (8,3,5) at H <= 3500
./bin/cuda_eslp -k 8 -m 3 -n 5 -H 3500 --all-T --table-bits 31 \
    --out results/trackA_k8_H3500.txt --ckpt results/ckpt_k8_H3500.txt

# 2. Theorem 1.2 (symmetric): (9,5,5) at H <= 500
./bin/cuda_eslp -k 9 -m 5 -n 5 -H 500 --table-bits 31 \
    --out results/trackD_9_5_5_H500.txt --ckpt results/ckpt_9_5_5_H500.txt

# 3. Theorem 1.2 (asymmetric): Unified (9,1,9), (9,2,8), (9,3,7), (9,4,6) at H <= 500
./bin/cuda_eslp -k 9 -m 4 -n 6 -H 500 --all-T --table-bits 31 \
    --out results/trackD_k9_allT_H500.txt --ckpt results/ckpt_k9_allT_H500.txt

# 4. Theorem 1.3: Symmetric (11,7,7) at H <= 140
./bin/cuda_eslp -k 11 -m 7 -n 7 -H 140 --table-bits 31 \
    --out results/trackE_11_7_7_H140.txt --ckpt results/ckpt_11_7_7_H140.txt

# 5. Theorem 1.4: Minimal symmetric (12,7,7) at H <= 150
# (Note: gpu_pipeline.log / Table 1 used --table-bits 30; --table-bits 31 gives identical output with fewer P_slice retries.)
./bin/cuda_eslp -k 12 -m 7 -n 7 -H 150 --table-bits 31 \
    --out results/trackB_12_7_7_H150.txt --ckpt results/ckpt_12_7_7_H150.txt

# 6. Theorem 1.5: Open symmetric (13,8,8) at H <= 100
./bin/cuda_eslp -k 13 -m 8 -n 8 -H 100 --table-bits 31 \
    --out results/trackC_13_8_8_H100.txt --ckpt results/ckpt_13_8_8_H100.txt

echo "=== [4/4] Verifying all discovered solutions in arbitrary-precision Python ==="
for f in results/track*.txt; do
    if [ -f "$f" ]; then
        python3 scripts/verify.py "$f"
    fi
done
echo "All scheduled L20 production runs completed cleanly."
