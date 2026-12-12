// cuda/cuda_eslp.cu
// Overflow-safe Segmented Conservation-Class Meet-in-the-Middle CUDA Engine for NVIDIA L20 (48GB VRAM).
// Shares exact Fermat divisibility conservation classes, Top-d narrow-strip bounds, and u256 verification.
//
// Compile on Linux + CUDA 12.x (NVIDIA L20 / Ada Lovelace sm_89):
//   nvcc -std=c++17 -O3 -arch=sm_89 -Iinclude cuda/cuda_eslp.cu -o bin/cuda_eslp

#include "u256.hpp"
#include "eslp_verify.hpp"
#include "fermat_sig.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <iostream>
#include <numeric>
#include <set>
#include <vector>

using namespace eslp;

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << " -> "       \
                      << cudaGetErrorString(err__) << std::endl;                         \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

static constexpr uint64_t EMPTY_KEY = 0xFFFFFFFFFFFFFFFFULL;
static constexpr uint64_t SENTINEL_KEY_SUB = 0xFFFFFFFFFFFFFFFEULL;
static constexpr int MAX_LINEAR_PROBE = 96;
static constexpr uint32_t MAX_COLLISION_BUF = 4'194'304;

// 16-byte aligned slot: 128-bit single-sector GDDR6 load/store on L20
struct __align__(16) HashSlot {
    uint64_t key;     // 64-bit sum mod 2^64 (EMPTY_KEY = empty)
    uint64_t payload; // bits [0..15]: b_last, [16..31]: b_prev, [32..63]: r2_prefix_global_idx
};

struct PrefixNode {
    uint64_t fp64;
    uint32_t rem;
    uint32_t upper_bound_next;
    uint16_t max_prefix_base; // max base among first (s2 - 2) elements
    uint16_t pad;
};

struct Side1PrefixNode {
    u256 pos_sum;
    u256 neg_sum;
    uint64_t fp64;
    uint32_t rem;
    uint32_t upper_bound_next;
};

struct CollisionRecord {
    uint32_t s1_prefix_idx;
    uint16_t s1_b_prev;
    uint16_t s1_b_last;
    uint64_t s2_payload;
};

struct SelfCollisionRecord {
    uint64_t payload_a;
    uint64_t payload_b;
};

__host__ __device__ __forceinline__ uint64_t sanitize_key(uint64_t fp) {
    return (fp == EMPTY_KEY) ? SENTINEL_KEY_SUB : fp;
}

__device__ __forceinline__ uint64_t mix64_hash(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}

__global__ void clear_hash_table_kernel(HashSlot* __restrict__ table, uint64_t cap_mask_plus_1) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = idx; i < cap_mask_plus_1; i += stride) {
        table[i].key = EMPTY_KEY;
        table[i].payload = 0ULL;
    }
}

// Builds Side-2 hash table for one R2 multiset inside a ConservationClass (also detects symmetric m==n self-collisions!)
__global__ void build_side2_kernel(
    const PrefixNode* __restrict__ prefixes,
    uint32_t num_prefixes,
    uint32_t prefix_id_offset,
    const uint32_t* __restrict__ bucket_prev,
    uint32_t bucket_prev_len,
    bool same_type_prev_last,
    const uint32_t* __restrict__ inv_last_flat,
    const uint32_t* __restrict__ inv_last_offsets,
    const uint64_t* __restrict__ d_fp64,
    const uint32_t* __restrict__ d_rem,
    uint32_t p_slice,
    uint32_t sl,
    uint32_t H,
    bool detect_self_collisions,
    HashSlot* __restrict__ table,
    uint64_t cap_mask,
    uint64_t max_fill,
    SelfCollisionRecord* __restrict__ self_cols,
    uint32_t* __restrict__ d_self_col_cnt,
    unsigned long long* __restrict__ d_inserted_count,
    uint32_t* __restrict__ d_overflow_flag)
{
    uint32_t pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= num_prefixes) return;
    if (*d_overflow_flag) return;

    PrefixNode pn = prefixes[pid];
    uint32_t lo = 0, hi = bucket_prev_len;
    if (pn.upper_bound_next < H && bucket_prev_len > 0 && bucket_prev[0] > pn.upper_bound_next) {
        while (lo < hi) {
            uint32_t mid = (lo + hi) >> 1;
            if (bucket_prev[mid] > pn.upper_bound_next) lo = mid + 1;
            else hi = mid;
        }
    }

    for (uint32_t i = lo; i < bucket_prev_len; ++i) {
        uint32_t b_prev = bucket_prev[i];
        uint64_t fp1 = pn.fp64 + d_fp64[b_prev];
        uint32_t rem1 = (p_slice == 1) ? 0U : ((pn.rem + d_rem[b_prev]) % p_slice);
        uint32_t req = (p_slice == 1) ? 0U : ((sl + p_slice - rem1) % p_slice);

        uint32_t inv_beg = inv_last_offsets[req];
        uint32_t inv_end = inv_last_offsets[req + 1];
        if (inv_beg == inv_end) continue;

        uint32_t bound_last = same_type_prev_last ? b_prev : H;
        uint32_t j = inv_beg;
        if (bound_last < H && inv_last_flat[inv_beg] > bound_last) {
            uint32_t jlo = inv_beg, jhi = inv_end;
            while (jlo < jhi) {
                uint32_t mid = (jlo + jhi) >> 1;
                if (inv_last_flat[mid] > bound_last) jlo = mid + 1;
                else jhi = mid;
            }
            j = jlo;
        }

        for (; j < inv_end; ++j) {
            uint32_t b_last = inv_last_flat[j];
            unsigned long long cur_cnt = atomicAdd(d_inserted_count, 1ULL);
            if (cur_cnt >= max_fill) {
                atomicOr(d_overflow_flag, 1U);
                return;
            }
            uint64_t key = sanitize_key(fp1 + d_fp64[b_last]);
            uint64_t payload = (static_cast<uint64_t>(prefix_id_offset + pid) << 32)
                             | (static_cast<uint64_t>(b_prev) << 16)
                             | static_cast<uint64_t>(b_last);

            uint64_t slot = mix64_hash(key) & cap_mask;
            bool inserted = false;
            for (int pr = 0; pr < MAX_LINEAR_PROBE; ++pr) {
                uint64_t prev_k = atomicCAS(
                    reinterpret_cast<unsigned long long*>(&table[slot].key),
                    static_cast<unsigned long long>(EMPTY_KEY),
                    static_cast<unsigned long long>(key));
                if (prev_k == EMPTY_KEY) {
                    table[slot].payload = payload;
                    inserted = true;
                    break;
                }
                if (detect_self_collisions && prev_k == key) {
                    // Wait briefly or read payload (may still be 0 in rare race; host verifies exact u256 anyway)
                    uint64_t other_pay = table[slot].payload;
                    if (other_pay != 0ULL) {
                        uint32_t sc_idx = atomicAdd(d_self_col_cnt, 1U);
                        if (sc_idx < MAX_COLLISION_BUF) {
                            self_cols[sc_idx] = SelfCollisionRecord{payload, other_pay};
                        } else {
                            atomicOr(d_overflow_flag, 8U);
                            return;
                        }
                    }
                }
                slot = (slot + 1ULL) & cap_mask;
            }
            if (!inserted) {
                atomicOr(d_overflow_flag, 2U);
                return;
            }
        }
    }
}

// Post-build deterministic self-collision sweep for m == n (race-free 100% exact check of duplicate keys in table!)
__global__ void sweep_self_collisions_kernel(
    const HashSlot* __restrict__ table,
    uint64_t cap_mask,
    SelfCollisionRecord* __restrict__ self_cols,
    uint32_t* __restrict__ d_self_col_cnt,
    uint32_t* __restrict__ d_overflow_flag)
{
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i > cap_mask || *d_overflow_flag) return;
    HashSlot me = table[i];
    if (me.key == EMPTY_KEY) return;

    uint64_t slot = mix64_hash(me.key) & cap_mask;
    for (int pr = 0; pr < MAX_LINEAR_PROBE; ++pr) {
        if (slot == i) break; // Only pair with slots strictly earlier in probe chain (unique unordered pair!)
        HashSlot other = table[slot];
        if (other.key == EMPTY_KEY) break;
        if (other.key == me.key) {
            uint32_t idx = atomicAdd(d_self_col_cnt, 1U);
            if (idx >= MAX_COLLISION_BUF) {
                atomicOr(d_overflow_flag, 8U);
                return;
            }
            self_cols[idx] = SelfCollisionRecord{me.payload, other.payload};
        }
        slot = (slot + 1ULL) & cap_mask;
    }
}

// Stream Side-1 probes with Top-d RHS Narrow-Strip Bound against unified ConservationClass VRAM table!
__global__ void probe_side1_kernel(
    const Side1PrefixNode* __restrict__ s1_prefixes,
    uint32_t num_s1_prefixes,
    uint32_t s1_prefix_offset,
    const uint32_t* __restrict__ bucket_prev,
    uint32_t bucket_prev_len,
    bool prev_is_neg,
    bool last_is_neg,
    bool same_order_prev_last,
    uint32_t rem_rhs_prev, // n - (idx_prev - m) when prev_is_neg
    uint32_t rem_rhs_last, // n - (idx_last - m) when last_is_neg
    const uint32_t* __restrict__ inv_last_flat,
    const uint32_t* __restrict__ inv_last_offsets,
    const u256* __restrict__ d_pow256,
    const uint64_t* __restrict__ d_fp64,
    const uint32_t* __restrict__ d_rem,
    u256 max_s2_sum,
    uint32_t p_slice,
    uint32_t sl,
    uint32_t H,
    const HashSlot* __restrict__ table,
    uint64_t cap_mask,
    CollisionRecord* __restrict__ out_collisions,
    uint32_t* __restrict__ d_collision_count,
    unsigned long long* __restrict__ d_probe_count,
    uint32_t* __restrict__ d_overflow_flag)
{
    uint32_t pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= num_s1_prefixes) return;
    if (*d_overflow_flag) return;

    Side1PrefixNode pn = s1_prefixes[pid];
    uint32_t lo = 0, hi = bucket_prev_len;
    if (pn.upper_bound_next < H && bucket_prev_len > 0 && bucket_prev[0] > pn.upper_bound_next) {
        while (lo < hi) {
            uint32_t mid = (lo + hi) >> 1;
            if (bucket_prev[mid] > pn.upper_bound_next) lo = mid + 1;
            else hi = mid;
        }
    }

    unsigned long long local_probes = 0;

    for (uint32_t i = lo; i < bucket_prev_len; ++i) {
        uint32_t x_prev = bucket_prev[i];
        u256 pos1 = pn.pos_sum;
        u256 neg1 = pn.neg_sum;
        uint64_t fp1 = pn.fp64;
        uint32_t rem1 = pn.rem;

        if (prev_is_neg) {
            if (pos1 <= neg1) break;
            u256 rem_before = pos1 - neg1;
            const u256& xp = d_pow256[x_prev];
            if (xp >= rem_before) continue;
            if (xp.mul_u64(rem_rhs_prev) < rem_before) break; // Top-d narrow-strip early break!
            neg1 += xp;
            fp1 -= d_fp64[x_prev];
            rem1 = (p_slice == 1) ? 0U : ((rem1 + p_slice - d_rem[x_prev]) % p_slice);
        } else {
            pos1 += d_pow256[x_prev];
            if (!last_is_neg && pos1 > max_s2_sum) continue;
            fp1 += d_fp64[x_prev];
            rem1 = (p_slice == 1) ? 0U : ((rem1 + d_rem[x_prev]) % p_slice);
        }

        uint32_t req = 0U;
        if (p_slice > 1) {
            req = last_is_neg ? ((rem1 + p_slice - sl) % p_slice)
                              : ((sl + p_slice - rem1) % p_slice);
        }
        uint32_t inv_beg = inv_last_offsets[req];
        uint32_t inv_end = inv_last_offsets[req + 1];
        if (inv_beg == inv_end) continue;

        uint32_t bound_last = same_order_prev_last ? x_prev : H;
        uint32_t j = inv_beg;
        if (bound_last < H && inv_last_flat[inv_beg] > bound_last) {
            uint32_t jlo = inv_beg, jhi = inv_end;
            while (jlo < jhi) {
                uint32_t mid = (jlo + jhi) >> 1;
                if (inv_last_flat[mid] > bound_last) jlo = mid + 1;
                else jhi = mid;
            }
            j = jlo;
        }

        if (last_is_neg) {
            if (pos1 <= neg1) continue;
            u256 rem_sum = pos1 - neg1;
            // Also binary-search skip x_last where x_last^k >= rem_sum!
            if (j < inv_end && d_pow256[inv_last_flat[j]] >= rem_sum) {
                uint32_t jlo = j, jhi = inv_end;
                while (jlo < jhi) {
                    uint32_t mid = (jlo + jhi) >> 1;
                    if (d_pow256[inv_last_flat[mid]] >= rem_sum) jlo = mid + 1;
                    else jhi = mid;
                }
                j = jlo;
            }
            for (; j < inv_end; ++j) {
                uint32_t x_last = inv_last_flat[j];
                const u256& xlp = d_pow256[x_last];
                if (xlp.mul_u64(rem_rhs_last) < rem_sum) break; // Top-d narrow-strip early break!
                uint64_t target_fp = sanitize_key(fp1 - d_fp64[x_last]);

                ++local_probes;
                uint64_t slot = mix64_hash(target_fp) & cap_mask;
                for (int pr = 0; pr < MAX_LINEAR_PROBE; ++pr) {
                    HashSlot hs = table[slot];
                    if (hs.key == EMPTY_KEY) break;
                    if (hs.key == target_fp) {
                        uint32_t cidx = atomicAdd(d_collision_count, 1U);
                        if (cidx >= MAX_COLLISION_BUF) {
                            atomicOr(d_overflow_flag, 4U);
                            return;
                        }
                        out_collisions[cidx] = CollisionRecord{
                            s1_prefix_offset + pid,
                            static_cast<uint16_t>(x_prev),
                            static_cast<uint16_t>(x_last),
                            hs.payload
                        };
                    }
                    slot = (slot + 1ULL) & cap_mask;
                }
            }
        } else {
            for (; j < inv_end; ++j) {
                uint32_t x_last = inv_last_flat[j];
                u256 pos2 = pos1 + d_pow256[x_last];
                if (pos2 > max_s2_sum) continue;
                uint64_t target_fp = sanitize_key(fp1 + d_fp64[x_last]);

                ++local_probes;
                uint64_t slot = mix64_hash(target_fp) & cap_mask;
                for (int pr = 0; pr < MAX_LINEAR_PROBE; ++pr) {
                    HashSlot hs = table[slot];
                    if (hs.key == EMPTY_KEY) break;
                    if (hs.key == target_fp) {
                        uint32_t cidx = atomicAdd(d_collision_count, 1U);
                        if (cidx >= MAX_COLLISION_BUF) {
                            atomicOr(d_overflow_flag, 4U);
                            return;
                        }
                        out_collisions[cidx] = CollisionRecord{
                            s1_prefix_offset + pid,
                            static_cast<uint16_t>(x_prev),
                            static_cast<uint16_t>(x_last),
                            hs.payload
                        };
                    }
                    slot = (slot + 1ULL) & cap_mask;
                }
            }
        }
    }
    if (local_probes > 0) {
        atomicAdd(d_probe_count, local_probes);
    }
}

static bool is_prime32(uint32_t n) {
    if (n < 2) return false;
    if (n % 2 == 0) return n == 2;
    for (uint32_t d = 3; d * d <= n; d += 2) if (n % d == 0) return false;
    return true;
}

static uint32_t next_slice_prime(int k, uint32_t min_p, const std::vector<FermatModulus>& fmods) {
    if (min_p <= 1) return 1;
    auto ok_f = [&](uint32_t p) {
        for (const auto& fm : fmods) if (p == fm.p) return false;
        return true;
    };
    const uint32_t ideal_gcd = (k % 2 == 0) ? 2U : 1U;
    uint32_t best = 0, best_g = UINT32_MAX;
    for (uint32_t p = std::max(3U, min_p); p <= min_p * 2U + 200U; ++p) {
        if (!is_prime32(p) || !ok_f(p)) continue;
        uint32_t g = std::gcd(static_cast<uint32_t>(k), p - 1);
        if (g < best_g) {
            best = p;
            best_g = g;
            if (g <= ideal_gcd) break;
        }
    }
    while (best == 0) {
        if (is_prime32(min_p) && ok_f(min_p)) best = min_p;
        else ++min_p;
    }
    return best;
}

static void usage(const char* prog) {
    std::cerr << "Usage: " << prog << " [-k <exp>] [-m <lhs>] [-n <rhs>] [-H <bound>] [--all-T] "
                 "[--table-bits <18..31>] [--out <file>] [--ckpt <file>]\n"
              << "  Requires: k >= 2, 1 <= m <= n, 6 <= m + n <= 20, 2 <= H <= 65535, "
                 "18 <= table_bits <= 31, and (m + n) * H^k < 2^256.\n";
}

int main(int argc, char** argv) {
    int k = 8, m = 3, n = 5;
    uint64_t H_in = 10000;
    bool all_T = false;
    int table_bits = 30;
    std::string out_file = "results/cuda_solutions.txt";
    std::string ckpt_file = "results/cuda_checkpoint.txt";

    try {
        for (int i = 1; i < argc; ++i) {
            if (!std::strcmp(argv[i], "-k") && i + 1 < argc) k = require_i32_strict(argv[++i]);
            else if (!std::strcmp(argv[i], "-m") && i + 1 < argc) m = require_i32_strict(argv[++i]);
            else if (!std::strcmp(argv[i], "-n") && i + 1 < argc) n = require_i32_strict(argv[++i]);
            else if (!std::strcmp(argv[i], "-H") && i + 1 < argc) H_in = require_u64_strict(argv[++i]);
            else if (!std::strcmp(argv[i], "--all-T")) all_T = true;
            else if (!std::strcmp(argv[i], "--table-bits") && i + 1 < argc) table_bits = require_i32_strict(argv[++i]);
            else if (!std::strcmp(argv[i], "--out") && i + 1 < argc) out_file = argv[++i];
            else if (!std::strcmp(argv[i], "--ckpt") && i + 1 < argc) ckpt_file = argv[++i];
            else {
                std::cerr << "Error: unrecognized or incomplete CLI option '" << argv[i] << "'.\n";
                usage(argv[0]);
                return 1;
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: invalid numeric argument '" << e.what() << "'.\n";
        usage(argv[0]);
        return 1;
    }

    if (k < 2 || m < 1 || n < m || n > 20 || (m + n) < 6 || (m + n) > 20 ||
        H_in < 2 || H_in > 65535 || table_bits < 18 || table_bits > 31 ||
        !u256::fits_power_sum(H_in, k, static_cast<uint64_t>(m + n))) {
        std::cerr << "Error: cuda_eslp requires k >= 2, 1 <= m <= n, 6 <= m + n <= 20, "
                     "2 <= H <= 65535, 18 <= table_bits <= 31, and (m + n) * H^k < 2^256.\n";
        usage(argv[0]);
        return 1;
    }
    const uint32_t H = static_cast<uint32_t>(H_in);

    const uint64_t table_cap = 1ULL << table_bits;
    const uint64_t cap_mask = table_cap - 1ULL;
    const uint64_t max_fill = static_cast<uint64_t>(table_cap * 0.65);

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "[CUDA-MITM] Device: " << prop.name
              << " (" << (prop.totalGlobalMem >> 20) << " MiB VRAM)\n"
              << "  Hash table: 2^" << table_bits << " slots (" << ((table_cap * sizeof(HashSlot)) >> 20)
              << " MiB), max_fill=" << max_fill << "\n";

    std::vector<std::pair<int, int>> targets;
    if (all_T) {
        int T = m + n;
        for (int mc = 1; mc <= m; ++mc) targets.push_back({mc, T - mc});
    } else {
        targets.push_back({m, n});
    }
    const int T = targets[0].first + targets[0].second;
    const int s2 = T - (T / 2);

    BasePartition part(k, H);
    GroupedSchedule sched = build_mitm_schedule(part, targets);
    std::cout << "  k=" << k << " H=" << H << " | conservation classes=" << sched.classes.size()
              << " (R2 multisets=" << sched.total_r2_multisets
              << ", S1 tasks=" << sched.total_s1_tasks << ")\n";

    std::set<size_t> done_classes;
    {
        std::ifstream ifs(ckpt_file);
        size_t cid;
        while (ifs >> cid) done_classes.insert(cid);
        if (!done_classes.empty()) {
            std::cout << "  Resuming from checkpoint: " << done_classes.size() << " / "
                      << sched.classes.size() << " classes completed.\n";
        }
    }

    std::vector<u256> h_pow256(H + 1);
    std::vector<uint64_t> h_fp64(H + 1);
    for (uint32_t x = 0; x <= H; ++x) {
        h_pow256[x] = u256::pow_u64(x, k);
        h_fp64[x] = h_pow256[x].w[0];
    }

    u256* d_pow256 = nullptr;
    uint64_t* d_fp64 = nullptr;
    uint32_t* d_rem = nullptr;
    HashSlot* d_table = nullptr;
    CollisionRecord* d_collisions = nullptr;
    SelfCollisionRecord* d_self_cols = nullptr;
    unsigned long long *d_ins_cnt = nullptr, *d_probe_cnt = nullptr;
    uint32_t *d_col_cnt = nullptr, *d_self_col_cnt = nullptr, *d_ovf_flag = nullptr;

    CUDA_CHECK(cudaMalloc(&d_pow256, (H + 1) * sizeof(u256)));
    CUDA_CHECK(cudaMalloc(&d_fp64, (H + 1) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_rem, (H + 1) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_table, table_cap * sizeof(HashSlot)));
    CUDA_CHECK(cudaMalloc(&d_collisions, MAX_COLLISION_BUF * sizeof(CollisionRecord)));
    CUDA_CHECK(cudaMalloc(&d_self_cols, MAX_COLLISION_BUF * sizeof(SelfCollisionRecord)));
    CUDA_CHECK(cudaMalloc(&d_ins_cnt, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_probe_cnt, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_col_cnt, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_self_col_cnt, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_ovf_flag, sizeof(uint32_t)));

    CUDA_CHECK(cudaMemcpy(d_pow256, h_pow256.data(), (H + 1) * sizeof(u256), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fp64, h_fp64.data(), (H + 1) * sizeof(uint64_t), cudaMemcpyHostToDevice));

    std::vector<uint32_t*> d_buckets(part.num_types, nullptr);
    for (uint32_t tau = 0; tau < part.num_types; ++tau) {
        if (!part.buckets[tau].empty()) {
            CUDA_CHECK(cudaMalloc(&d_buckets[tau], part.buckets[tau].size() * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemcpy(d_buckets[tau], part.buckets[tau].data(),
                                  part.buckets[tau].size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        }
    }

    std::vector<VerifiedSolution> all_sols;
    auto record_sol = [&](int tm, int tn, std::vector<uint32_t>&& cl, std::vector<uint32_t>&& cr) {
        VerifiedSolution vsol;
        if (canonicalize_and_verify(k, std::move(cl), std::move(cr), tm, tn, vsol)) {
            for (const auto& ex : all_sols) if (ex == vsol) return;
            all_sols.push_back(vsol);
            std::cout << "  >>> [GPU] FOUND PRIMITIVE SOLUTION [H=" << vsol.height()
                      << "]: " << vsol.to_euler_string() << std::endl;
            std::ofstream ofs(out_file, std::ios::app);
            ofs << vsol.to_euler_string() << "\n";
        }
    };

    unsigned long long grand_s2 = 0, grand_s1 = 0;
    auto t_start = std::chrono::steady_clock::now();
    u256 max_s2_sum = h_pow256[H].mul_u64(static_cast<uint64_t>(s2));

    for (size_t cid = 0; cid < sched.classes.size(); ++cid) {
        if (done_classes.count(cid)) continue;
        const auto& cls = sched.classes[cid];
        if (cls.est_r2_tuples == 0.0) continue;

        uint32_t min_sl = static_cast<uint32_t>(std::ceil(cls.est_r2_tuples / static_cast<double>(max_fill * 0.80)));
        uint32_t p_slice = (min_sl <= 1) ? 1U : next_slice_prime(k, min_sl, part.moduli);

        bool cls_done = false;
        while (!cls_done) {
            std::vector<uint32_t> h_rem(H + 1, 0);
            for (uint32_t x = 1; x <= H; ++x) {
                h_rem[x] = (p_slice == 1) ? 0U : static_cast<uint32_t>(h_pow256[x].mod_u64(p_slice));
            }
            CUDA_CHECK(cudaMemcpy(d_rem, h_rem.data(), (H + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice));

            std::vector<uint32_t*> d_inv_flat(part.num_types, nullptr);
            std::vector<uint32_t*> d_inv_off(part.num_types, nullptr);
            for (uint32_t tau = 0; tau < part.num_types; ++tau) {
                std::vector<std::vector<uint32_t>> by_r(p_slice);
                for (uint32_t x : part.buckets[tau]) by_r[h_rem[x]].push_back(x);
                std::vector<uint32_t> flat, off(p_slice + 1, 0);
                for (uint32_t r = 0; r < p_slice; ++r) {
                    off[r + 1] = off[r] + static_cast<uint32_t>(by_r[r].size());
                    flat.insert(flat.end(), by_r[r].begin(), by_r[r].end());
                }
                if (!flat.empty()) {
                    CUDA_CHECK(cudaMalloc(&d_inv_flat[tau], flat.size() * sizeof(uint32_t)));
                    CUDA_CHECK(cudaMemcpy(d_inv_flat[tau], flat.data(), flat.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
                }
                CUDA_CHECK(cudaMalloc(&d_inv_off[tau], off.size() * sizeof(uint32_t)));
                CUDA_CHECK(cudaMemcpy(d_inv_off[tau], off.data(), off.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            }

            // Pre-enumerate (s2 - 2) prefixes across all R2 multisets in `cls`
            struct R2Batch {
                uint8_t tau_prev;
                uint8_t tau_last;
                uint32_t global_offset;
                std::vector<PrefixNode> nodes;
            };
            std::vector<R2Batch> r2_batches;
            std::vector<std::array<uint16_t, 8>> global_r2_pref_bases;

            for (const auto& r2_types : cls.r2_multisets) {
                R2Batch batch{r2_types[s2 - 2], r2_types[s2 - 1], static_cast<uint32_t>(global_r2_pref_bases.size()), {}};
                uint32_t cur_r2[10] = {0};
                auto gen_r2 = [&](auto& self, int idx, size_t start_pos, uint64_t fp_acc, uint32_t rem_acc) -> void {
                    if (idx == s2 - 2) {
                        uint32_t ub = (idx > 0 && r2_types[idx] == r2_types[idx - 1]) ? cur_r2[idx - 1] : H;
                        uint16_t mx = 0;
                        std::array<uint16_t, 8> pb{};
                        for (int q = 0; q < s2 - 2; ++q) {
                            pb[q] = static_cast<uint16_t>(cur_r2[q]);
                            mx = std::max(mx, pb[q]);
                        }
                        batch.nodes.push_back(PrefixNode{fp_acc, rem_acc, ub, mx, 0});
                        global_r2_pref_bases.push_back(pb);
                        return;
                    }
                    uint8_t tau = r2_types[idx];
                    const auto& bv = part.buckets[tau];
                    bool next_same = (r2_types[idx + 1] == tau);
                    for (size_t pos = start_pos; pos < bv.size(); ++pos) {
                        uint32_t b = bv[pos];
                        cur_r2[idx] = b;
                        uint32_t nr = (p_slice == 1) ? 0U : ((rem_acc + h_rem[b]) % p_slice);
                        self(self, idx + 1, next_same ? pos : 0, fp_acc + h_fp64[b], nr);
                    }
                };
                gen_r2(gen_r2, 0, 0, 0ULL, 0U);
                if (!batch.nodes.empty()) r2_batches.push_back(std::move(batch));
            }
            if (global_r2_pref_bases.size() > UINT32_MAX) {
                std::cerr << "Fatal: Side-2 prefix count exceeds 32-bit payload index limit\n";
                std::exit(1);
            }

            // Dynamically size active hash table slice capacity between 2^18 (4 MiB, L2-cache resident!) and table_cap
            double est_per_slice = cls.est_r2_tuples / static_cast<double>(p_slice);
            int cur_bits = 18;
            while (cur_bits < table_bits && (static_cast<double>(1ULL << cur_bits) * 0.50) < est_per_slice) {
                ++cur_bits;
            }
            const uint64_t cur_cap = 1ULL << cur_bits;
            const uint64_t cur_mask = cur_cap - 1ULL;
            const uint64_t cur_max_fill = static_cast<uint64_t>(cur_cap * 0.65);

            bool slice_overflow = false;
            for (uint32_t sl = 0; sl < p_slice && !slice_overflow; ++sl) {
                uint32_t cgrid = static_cast<uint32_t>(std::min<uint64_t>(2048ULL, (cur_cap + 255ULL) / 256ULL));
                clear_hash_table_kernel<<<cgrid, 256>>>(d_table, cur_cap);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaMemset(d_ins_cnt, 0, sizeof(unsigned long long)));
                CUDA_CHECK(cudaMemset(d_self_col_cnt, 0, sizeof(uint32_t)));
                CUDA_CHECK(cudaMemset(d_ovf_flag, 0, sizeof(uint32_t)));

                for (const auto& batch : r2_batches) {
                    PrefixNode* d_pref = nullptr;
                    CUDA_CHECK(cudaMalloc(&d_pref, batch.nodes.size() * sizeof(PrefixNode)));
                    CUDA_CHECK(cudaMemcpy(d_pref, batch.nodes.data(), batch.nodes.size() * sizeof(PrefixNode), cudaMemcpyHostToDevice));
                    uint32_t grid = static_cast<uint32_t>((batch.nodes.size() + 255) / 256);
                    build_side2_kernel<<<grid, 256>>>(
                        d_pref, static_cast<uint32_t>(batch.nodes.size()), batch.global_offset,
                        d_buckets[batch.tau_prev], static_cast<uint32_t>(part.buckets[batch.tau_prev].size()),
                        (batch.tau_prev == batch.tau_last),
                        d_inv_flat[batch.tau_last], d_inv_off[batch.tau_last],
                        d_fp64, d_rem, p_slice, sl, H, false,
                        d_table, cur_mask, cur_max_fill, d_self_cols, d_self_col_cnt, d_ins_cnt, d_ovf_flag);
                    CUDA_CHECK(cudaGetLastError());
                    CUDA_CHECK(cudaFree(d_pref));

                    uint32_t h_ovf = 0;
                    CUDA_CHECK(cudaMemcpy(&h_ovf, d_ovf_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost));
                    if (h_ovf != 0) { slice_overflow = true; break; }
                }
                if (slice_overflow) break;

                unsigned long long h_ins = 0;
                CUDA_CHECK(cudaMemcpy(&h_ins, d_ins_cnt, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                if (h_ins == 0) continue;
                grand_s2 += h_ins;

                // Race-free symmetric m == n self-collision sweep
                if (cls.check_symmetric_mm) {
                    CUDA_CHECK(cudaMemset(d_self_col_cnt, 0, sizeof(uint32_t)));
                    uint32_t sgrid = static_cast<uint32_t>((cur_cap + 255ULL) / 256ULL);
                    sweep_self_collisions_kernel<<<sgrid, 256>>>(d_table, cur_mask, d_self_cols, d_self_col_cnt, d_ovf_flag);
                    CUDA_CHECK(cudaGetLastError());
                    uint32_t h_ovf = 0, h_sc = 0;
                    CUDA_CHECK(cudaMemcpy(&h_ovf, d_ovf_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(&h_sc, d_self_col_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost));
                    if (h_ovf != 0) { slice_overflow = true; break; }
                    if (h_sc > 0) {
                        std::vector<SelfCollisionRecord> scs(h_sc);
                        CUDA_CHECK(cudaMemcpy(scs.data(), d_self_cols, h_sc * sizeof(SelfCollisionRecord), cudaMemcpyDeviceToHost));
                        auto unpack_r2 = [&](uint64_t pay) {
                            std::vector<uint32_t> out(s2);
                            uint32_t pid = static_cast<uint32_t>(pay >> 32);
                            const auto& pb = global_r2_pref_bases[pid];
                            for (int q = 0; q < s2 - 2; ++q) out[q] = pb[q];
                            out[s2 - 2] = static_cast<uint32_t>((pay >> 16) & 0xFFFFU);
                            out[s2 - 1] = static_cast<uint32_t>(pay & 0xFFFFU);
                            return out;
                        };
                        for (const auto& sc : scs) {
                            record_sol(s2, s2, unpack_r2(sc.payload_a), unpack_r2(sc.payload_b));
                        }
                    }
                }

                // Asymmetric Side-1 tasks with Top-d narrow-strip bounds
                for (const auto& task : cls.s1_tasks) {
                    const int tm = task.m;
                    const int tn = task.n;
                    const int d = static_cast<int>(task.r1_types.size());
                    const int s1 = tm + d;

                    std::vector<Side1PrefixNode> s1_prefs;
                    std::vector<std::array<uint16_t, 8>> s1_pref_bases;
                    uint32_t cur_s1[10] = {0};

                    auto gen_s1 = [&](auto& self, int idx, size_t start_pos, uint32_t prev_neg,
                                      const u256& psum, const u256& nsum,
                                      uint64_t fp_acc, uint32_t rem_acc) -> void {
                        if (idx == s1 - 2) {
                            bool next_neg = (idx >= tm);
                            uint32_t ub = H;
                            if (!next_neg && idx > 0 && task.lhs_types[idx] == task.lhs_types[idx - 1]) ub = cur_s1[idx - 1];
                            else if (next_neg) ub = prev_neg;
                            s1_prefs.push_back(Side1PrefixNode{psum, nsum, fp_acc, rem_acc, ub});
                            std::array<uint16_t, 8> sb{};
                            for (int q = 0; q < s1 - 2; ++q) sb[q] = static_cast<uint16_t>(cur_s1[q]);
                            s1_pref_bases.push_back(sb);
                            return;
                        }
                        bool is_neg = (idx >= tm);
                        uint8_t tau = is_neg ? task.r1_types[idx - tm] : task.lhs_types[idx];
                        const auto& bv = part.buckets[tau];
                        if (!is_neg) {
                            bool next_pos = ((idx + 1) < tm);
                            bool next_same = next_pos && (task.lhs_types[idx + 1] == tau);
                            for (size_t pos = start_pos; pos < bv.size(); ++pos) {
                                uint32_t x = bv[pos];
                                u256 np = psum + h_pow256[x];
                                if (d == 0 && np > max_s2_sum) continue;
                                cur_s1[idx] = x;
                                uint32_t nr = (p_slice == 1) ? 0U : ((rem_acc + h_rem[x]) % p_slice);
                                self(self, idx + 1, next_same ? pos : 0, H, np, nsum, fp_acc + h_fp64[x], nr);
                            }
                        } else {
                            if (psum <= nsum) return;
                            u256 rem_sum = psum - nsum;
                            uint64_t rem_rhs = static_cast<uint64_t>(tn - (idx - tm));
                            for (size_t pos = 0; pos < bv.size(); ++pos) {
                                uint32_t y = bv[pos];
                                if (y > prev_neg) continue;
                                const u256& yp = h_pow256[y];
                                if (yp >= rem_sum) continue;
                                if (yp.mul_u64(rem_rhs) < rem_sum) break;
                                cur_s1[idx] = y;
                                uint32_t nr = (p_slice == 1) ? 0U : ((rem_acc + p_slice - h_rem[y]) % p_slice);
                                self(self, idx + 1, 0, y, psum, nsum + yp, fp_acc - h_fp64[y], nr);
                            }
                        }
                    };
                    gen_s1(gen_s1, 0, 0, H, u256(0), u256(0), 0ULL, 0U);
                    if (s1_prefs.empty()) continue;
                    if (s1_prefs.size() > UINT32_MAX) {
                        std::cerr << "Fatal: Side-1 prefix count exceeds 32-bit CollisionRecord index limit\n";
                        std::exit(1);
                    }

                    const size_t BATCH = 16'777'216;
                    Side1PrefixNode* d_s1_pref = nullptr;
                    CUDA_CHECK(cudaMalloc(&d_s1_pref, std::min(BATCH, s1_prefs.size()) * sizeof(Side1PrefixNode)));

                    bool prev_neg = ((s1 - 2) >= tm);
                    bool last_neg = ((s1 - 1) >= tm);
                    uint8_t tau_prev = prev_neg ? task.r1_types[s1 - 2 - tm] : task.lhs_types[s1 - 2];
                    uint8_t tau_last = last_neg ? task.r1_types[s1 - 1 - tm] : task.lhs_types[s1 - 1];
                    bool same_order_pl = (prev_neg && last_neg) || (!prev_neg && !last_neg && (tau_prev == tau_last));
                    uint32_t rem_rhs_prev = prev_neg ? static_cast<uint32_t>(tn - (s1 - 2 - tm)) : 0U;
                    uint32_t rem_rhs_last = last_neg ? static_cast<uint32_t>(tn - (s1 - 1 - tm)) : 0U;

                    for (size_t off = 0; off < s1_prefs.size(); off += BATCH) {
                        uint32_t bsz = static_cast<uint32_t>(std::min(BATCH, s1_prefs.size() - off));
                        CUDA_CHECK(cudaMemcpy(d_s1_pref, s1_prefs.data() + off, bsz * sizeof(Side1PrefixNode), cudaMemcpyHostToDevice));
                        CUDA_CHECK(cudaMemset(d_col_cnt, 0, sizeof(uint32_t)));
                        CUDA_CHECK(cudaMemset(d_probe_cnt, 0, sizeof(unsigned long long)));

                        uint32_t grid = (bsz + 255U) / 256U;
                        probe_side1_kernel<<<grid, 256>>>(
                            d_s1_pref, bsz, static_cast<uint32_t>(off),
                            d_buckets[tau_prev], static_cast<uint32_t>(part.buckets[tau_prev].size()),
                            prev_neg, last_neg, same_order_pl, rem_rhs_prev, rem_rhs_last,
                            d_inv_flat[tau_last], d_inv_off[tau_last],
                            d_pow256, d_fp64, d_rem, max_s2_sum, p_slice, sl, H,
                            d_table, cur_mask, d_collisions, d_col_cnt, d_probe_cnt, d_ovf_flag);
                        CUDA_CHECK(cudaGetLastError());

                        uint32_t h_ovf = 0, h_col = 0;
                        unsigned long long h_prb = 0;
                        CUDA_CHECK(cudaMemcpy(&h_ovf, d_ovf_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost));
                        CUDA_CHECK(cudaMemcpy(&h_col, d_col_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost));
                        CUDA_CHECK(cudaMemcpy(&h_prb, d_probe_cnt, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                        if (h_ovf != 0) { slice_overflow = true; break; }
                        grand_s1 += h_prb;

                        if (h_col > 0) {
                            std::vector<CollisionRecord> recs(h_col);
                            CUDA_CHECK(cudaMemcpy(recs.data(), d_collisions, h_col * sizeof(CollisionRecord), cudaMemcpyDeviceToHost));
                            for (const auto& rc : recs) {
                                uint32_t r2_pid = static_cast<uint32_t>(rc.s2_payload >> 32);
                                uint32_t r2_bprev = static_cast<uint32_t>((rc.s2_payload >> 16) & 0xFFFFU);
                                uint32_t r2_blast = static_cast<uint32_t>(rc.s2_payload & 0xFFFFU);
                                const auto& rpb = global_r2_pref_bases[r2_pid];

                                // Enforce y_{d-1} >= max(R2) when d > 0
                                if (d > 0) {
                                    uint32_t max_r2 = std::max(r2_bprev, r2_blast);
                                    for (int q = 0; q < s2 - 2; ++q) max_r2 = std::max<uint32_t>(max_r2, rpb[q]);
                                    if (rc.s1_b_last < max_r2) continue;
                                }

                                std::vector<uint32_t> cand_l(tm), cand_r(tn);
                                const auto& spb = s1_pref_bases[rc.s1_prefix_idx];
                                uint32_t s1_all[10] = {0};
                                for (int q = 0; q < s1 - 2; ++q) s1_all[q] = spb[q];
                                s1_all[s1 - 2] = rc.s1_b_prev;
                                s1_all[s1 - 1] = rc.s1_b_last;

                                for (int q = 0; q < tm; ++q) cand_l[q] = s1_all[q];
                                for (int q = 0; q < d; ++q) cand_r[q] = s1_all[tm + q];
                                for (int q = 0; q < s2 - 2; ++q) cand_r[d + q] = rpb[q];
                                cand_r[d + s2 - 2] = r2_bprev;
                                cand_r[d + s2 - 1] = r2_blast;

                                record_sol(tm, tn, std::move(cand_l), std::move(cand_r));
                            }
                        }
                    }
                    CUDA_CHECK(cudaFree(d_s1_pref));
                    if (slice_overflow) break;
                }
            }

            for (uint32_t tau = 0; tau < part.num_types; ++tau) {
                if (d_inv_flat[tau]) CUDA_CHECK(cudaFree(d_inv_flat[tau]));
                if (d_inv_off[tau]) CUDA_CHECK(cudaFree(d_inv_off[tau]));
            }

            if (slice_overflow) {
                uint32_t new_p = next_slice_prime(k, p_slice * 2U + 1U, part.moduli);
                std::cout << "  [GPU-OVERFLOW-GUARD] Class " << cid << " hit cap; refining P_slice "
                          << p_slice << " -> " << new_p << " (zero drops)\n";
                p_slice = new_p;
            } else {
                cls_done = true;
                std::ofstream ck(ckpt_file, std::ios::app);
                ck << cid << "\n";
            }
        }
    }

    auto t_end = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t_end - t_start).count();
    std::cout << "=========================================================\n"
              << "[CUDA SUMMARY] Finished in " << sec << " s\n"
              << "  Total Side-2 built : " << grand_s2 << "\n"
              << "  Total Side-1 probes: " << grand_s1 << " (" << (grand_s1 / std::max(1e-9, sec) / 1e9) << " Gprobes/s)\n"
              << "  Solutions found    : " << all_sols.size() << "\n";
    return 0;
}
