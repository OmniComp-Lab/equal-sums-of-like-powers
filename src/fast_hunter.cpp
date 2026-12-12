// src/fast_hunter.cpp
// Multi-threaded Constructive Structured-Subpool & Top-Cancelation MITM Hunter
// Runs on host Xeon CPUs alongside the GPU exhaustive engine to hunt FIRST EVER solutions
// in supercritical OPEN cells: (12,6,8), (12,6,9), (12,6,10), (11,6,7), (11,5,8), (10,4,7), (13,8,8).

#include "u256.hpp"
#include "eslp_verify.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <exception>
#include <fstream>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

using namespace eslp;

struct __attribute__((packed)) FastSlot {
    uint64_t fp64;
    uint16_t idx[7]; // indices into pool[] (supports up to 7-tuples)
};

static void usage(const char* prog) {
    std::cerr << "Usage: " << prog << " [-k <exp>] [-m <lhs>] [-n <rhs>] [-H <bound>] [-B <pool>] "
                 "[--rounds <R>] [--threads <N>] [--seed <S>] [--out <file>]\n"
              << "  Requires: k >= 2, 1 <= m <= n, 4 <= m + n <= 16, 4 <= H <= 65535, "
                 "4 <= B <= 65535, rounds >= 1, 0 <= threads <= 4096, and (m + n) * H^k < 2^256.\n";
}

int main(int argc, char** argv) {
    int k = 12, m = 6, n = 8;
    uint64_t H_in = 650;
    uint64_t pool_in = 58;
    int rounds = 100000;
    uint64_t threads_in = std::max(1U, std::thread::hardware_concurrency());
    uint64_t seed = 20261211ULL;
    std::string out_file = "results/hunter_solutions.txt";

    try {
        for (int i = 1; i < argc; ++i) {
            if (!std::strcmp(argv[i], "-k") && i + 1 < argc) k = require_i32_strict(argv[++i]);
            else if (!std::strcmp(argv[i], "-m") && i + 1 < argc) m = require_i32_strict(argv[++i]);
            else if (!std::strcmp(argv[i], "-n") && i + 1 < argc) n = require_i32_strict(argv[++i]);
            else if (!std::strcmp(argv[i], "-H") && i + 1 < argc) H_in = require_u64_strict(argv[++i]);
            else if (!std::strcmp(argv[i], "-B") && i + 1 < argc) pool_in = require_u64_strict(argv[++i]);
            else if (!std::strcmp(argv[i], "--rounds") && i + 1 < argc) rounds = require_i32_strict(argv[++i]);
            else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) threads_in = require_u64_strict(argv[++i]);
            else if (!std::strcmp(argv[i], "--seed") && i + 1 < argc) seed = require_u64_strict(argv[++i]);
            else if (!std::strcmp(argv[i], "--out") && i + 1 < argc) out_file = argv[++i];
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

    if (k < 2 || m < 1 || n < m || n > 16 || threads_in > 4096) {
        std::cerr << "Error: fast_hunter requires k >= 2, 1 <= m <= n, 4 <= m + n <= 16, "
                     "4 <= H <= 65535, 4 <= B <= 65535, rounds >= 1, 0 <= threads <= 4096, "
                     "and (m + n) * H^k < 2^256.\n";
        usage(argv[0]);
        return 1;
    }
    const unsigned threads = (threads_in == 0) ? 1U : static_cast<unsigned>(threads_in);

    const int T = m + n;
    const int anchor_lhs = (m > 7) ? (m - 7) : 0;
    const int anchor_rhs = (T - anchor_lhs > 14) ? (T - anchor_lhs - 14) : 0;
    const int eff_m = m - anchor_lhs;
    const int eff_n = n - anchor_rhs;
    const int eff_T = eff_m + eff_n;
    const int eff_s1 = eff_T / 2;
    const int eff_s2 = eff_T - eff_s1;
    const int eff_d = eff_s1 - eff_m;

    if (k < 2 || m < 1 || n < m || T < 4 || T > 16 ||
        H_in < 4 || H_in > 65535 || pool_in < 4 || pool_in > 65535 || rounds < 1 ||
        eff_m < 1 || eff_m > 7 || eff_n < 1 || eff_s1 > 8 || eff_s2 < 2 || eff_s2 > 7 || eff_d < 0 ||
        !u256::fits_power_sum(H_in, k, static_cast<uint64_t>(T))) {
        std::cerr << "Error: fast_hunter requires k >= 2, 1 <= m <= n, 4 <= m + n <= 16, "
                     "4 <= H <= 65535, 4 <= B <= 65535, rounds >= 1, 0 <= threads <= 4096, "
                     "and (m + n) * H^k < 2^256.\n";
        usage(argv[0]);
        return 1;
    }
    const uint32_t H = static_cast<uint32_t>(H_in);
    const size_t pool_size = static_cast<size_t>(pool_in);

    std::vector<u256> pow256(H + 1);
    std::vector<uint64_t> fp64(H + 1);
    for (uint32_t x = 0; x <= H; ++x) {
        pow256[x] = u256::pow_u64(x, k);
        fp64[x] = pow256[x].w[0];
    }

    // Weight bases by Fermat prime divisibility (multiples of 2, 3, 5, 7, 11, 13, 23 are heavily enriched in ESLP records!)
    std::vector<double> weights(H + 1, 1.0);
    for (uint32_t x = 1; x <= H; ++x) {
        double w = 1.0;
        if (k % 2 == 0 && x % 2 == 0) w *= 1.8;
        if (k % 2 == 0 && x % 3 == 0) w *= 1.6;
        if (k % 4 == 0 && x % 5 == 0) w *= 1.5;
        if (k % 6 == 0 && x % 7 == 0) w *= 1.8;
        if (k == 10 && x % 11 == 0)   w *= 2.5;
        if (k == 11 && x % 23 == 0)   w *= 2.0;
        if (k == 12 && x % 13 == 0)   w *= 2.5;
        if (x <= 40) w *= 1.5;
        weights[x] = w;
    }

    std::cout << "[FAST-HUNTER] Target (" << k << "," << m << "," << n << ") H<=" << H
              << " pool_B=" << pool_size << " threads=" << threads << " rounds=" << rounds << std::endl;

    std::mutex sol_mtx;
    std::vector<VerifiedSolution> found;
    std::mt19937_64 rng(seed);

    for (int rnd = 1; rnd <= rounds; ++rnd) {
        // Sample `pool_size` distinct bases in [1, H] without replacement (plus a random near-cancel top pair [top, top+delta]!)
        std::vector<uint32_t> pool;
        pool.reserve(pool_size);
        std::vector<uint8_t> picked(H + 1, 0);

        std::uniform_int_distribution<uint32_t> top_dist(std::max<uint32_t>(1U, H / 4), H);
        std::uniform_int_distribution<uint32_t> delta_dist(1, 12);
        uint32_t top_a = top_dist(rng);
        uint32_t top_b = std::min(H, top_a + delta_dist(rng));
        pool.push_back(top_a); picked[top_a] = 1;
        if (!picked[top_b]) { pool.push_back(top_b); picked[top_b] = 1; }
        if (!picked[1])     { pool.push_back(1);     picked[1] = 1; }

        std::discrete_distribution<uint32_t> wdist(weights.begin(), weights.end());
        while (pool.size() < std::min<size_t>(pool_size, H)) {
            uint32_t x = wdist(rng);
            if (x >= 1 && x <= H && !picked[x]) {
                picked[x] = 1;
                pool.push_back(x);
            }
        }
        std::sort(pool.begin(), pool.end(), std::greater<uint32_t>());
        const size_t B = pool.size();

        // Sample disjoint LHS and RHS anchors when m > 7 or T - anchor_lhs > 14
        std::vector<uint32_t> anchors_lhs;
        uint64_t anchor_lhs_fp = 0;
        u256 anchor_lhs_sum(0);
        for (int a = 0; a < anchor_lhs; ++a) {
            uint32_t ax = pool[(static_cast<size_t>(rnd) * 5 + static_cast<size_t>(a) * 11) % B];
            anchors_lhs.push_back(ax);
            anchor_lhs_fp += fp64[ax];
            anchor_lhs_sum += pow256[ax];
        }

        std::vector<uint32_t> anchors_rhs;
        uint64_t anchor_rhs_fp = 0;
        u256 anchor_rhs_sum(0);
        size_t rhs_cursor = (static_cast<size_t>(rnd) * 7) % B;
        for (int a = 0; a < anchor_rhs; ++a) {
            size_t idx_pick = rhs_cursor;
            for (size_t step = 0; step < B; ++step) {
                size_t cand_i = (rhs_cursor + step) % B;
                uint32_t cand_x = pool[cand_i];
                if (std::find(anchors_lhs.begin(), anchors_lhs.end(), cand_x) == anchors_lhs.end()) {
                    idx_pick = cand_i;
                    break;
                }
            }
            uint32_t ax = pool[idx_pick];
            anchors_rhs.push_back(ax);
            anchor_rhs_fp += fp64[ax];
            anchor_rhs_sum += pow256[ax];
            rhs_cursor = (idx_pick + 13) % B;
        }

        // 1. Build Side-2 table of `eff_s2`-multisets from `pool[0..B-1]` in parallel across outer index i0
        std::vector<std::vector<FastSlot>> thread_tables(threads);
        std::atomic<size_t> next_i0{0};
        auto build_worker = [&](unsigned tid) {
            auto& loc = thread_tables[tid];
            uint16_t cur[7] = {0};
            auto rec = [&](auto& self, int depth, size_t start_i, uint64_t fp_acc) -> void {
                if (depth == eff_s2 - 1) {
                    for (size_t i = start_i; i < B; ++i) {
                        FastSlot fs{};
                        fs.fp64 = fp_acc + fp64[pool[i]];
                        for (int q = 0; q < eff_s2 - 1; ++q) fs.idx[q] = cur[q];
                        fs.idx[eff_s2 - 1] = static_cast<uint16_t>(i);
                        loc.push_back(fs);
                    }
                    return;
                }
                for (size_t i = start_i; i < B; ++i) {
                    cur[depth] = static_cast<uint16_t>(i);
                    self(self, depth + 1, i, fp_acc + fp64[pool[i]]);
                }
            };
            while (true) {
                size_t i0 = next_i0.fetch_add(1, std::memory_order_relaxed);
                if (i0 >= B) break;
                cur[0] = static_cast<uint16_t>(i0);
                rec(rec, 1, i0, anchor_rhs_fp + fp64[pool[i0]]);
            }
        };
        {
            std::vector<std::thread> workers;
            for (unsigned t = 0; t < threads; ++t) workers.emplace_back(build_worker, t);
            for (auto& th : workers) th.join();
        }

        size_t total_s2 = 0;
        for (const auto& v : thread_tables) total_s2 += v.size();
        if (total_s2 == 0) continue;

        // Partition into 2^20 radix buckets for fast parallel sort & O(1) lookup
        constexpr uint64_t FIB = 0x9E3779B97F4A7C15ULL;
        int dir_bits = 10;
        while ((1ULL << dir_bits) < total_s2 && dir_bits < 24) ++dir_bits;
        const size_t dir_sz = 1ULL << dir_bits;
        const int shift = 64 - dir_bits;

        std::vector<FastSlot> table;
        table.reserve(total_s2);
        for (auto& v : thread_tables) {
            table.insert(table.end(), v.begin(), v.end());
            std::vector<FastSlot>().swap(v);
        }

        // Parallel sort in `threads` chunks then inplace_merge
        size_t chunk = (table.size() + threads - 1) / threads;
        auto cmp = [shift](const FastSlot& a, const FastSlot& b) {
            uint64_t ha = (a.fp64 * FIB) >> shift;
            uint64_t hb = (b.fp64 * FIB) >> shift;
            return (ha != hb) ? (ha < hb) : (a.fp64 < b.fp64);
        };
        {
            std::vector<std::thread> sorters;
            for (unsigned t = 0; t < threads; ++t) {
                size_t beg = std::min(table.size(), t * chunk);
                size_t end = std::min(table.size(), (t + 1) * chunk);
                if (beg < end) {
                    sorters.emplace_back([&, beg, end]() { std::sort(table.begin() + beg, table.begin() + end, cmp); });
                }
            }
            for (auto& th : sorters) th.join();
            for (unsigned step = 1; step < threads; step *= 2) {
                std::vector<std::thread> mergers;
                for (unsigned t = 0; t + step < threads; t += 2 * step) {
                    size_t beg = std::min(table.size(), t * chunk);
                    size_t mid = std::min(table.size(), (t + step) * chunk);
                    size_t end = std::min(table.size(), std::min<size_t>(threads, t + 2 * step) * chunk);
                    if (beg < mid && mid < end) {
                        mergers.emplace_back([&, beg, mid, end]() {
                            std::inplace_merge(table.begin() + beg, table.begin() + mid, table.begin() + end, cmp);
                        });
                    }
                }
                for (auto& th : mergers) th.join();
            }
        }

        std::vector<uint32_t> heads(dir_sz + 1, 0U);
        for (const auto& fs : table) heads[((fs.fp64 * FIB) >> shift) + 1]++;
        for (size_t b = 0; b < dir_sz; ++b) heads[b + 1] += heads[b];

        // 2. Parallel Side-1 probe: eff_m positive vars from pool (non-increasing) minus eff_d negative vars from pool
        std::atomic<size_t> next_p0{0};
        auto probe_worker = [&]() {
            uint32_t s1_b[8] = {0};
            auto rec_neg = [&](auto& self_n, int nd, size_t start_ni, const u256& psum, const u256& nsum, uint64_t fp_acc) -> void {
                u256 rem = psum - nsum;
                uint64_t rem_cnt = static_cast<uint64_t>(eff_n - nd);
                if (nd == eff_d - 1) {
                    for (size_t i = start_ni; i < B; ++i) {
                        uint32_t y = pool[i];
                        const u256& yp = pow256[y];
                        if (yp >= rem) continue;
                        if (yp.mul_u64(rem_cnt) < rem) break;
                        uint64_t tfp = fp_acc - fp64[y];
                        size_t bk = static_cast<size_t>((tfp * FIB) >> shift);
                        for (uint32_t ti = heads[bk]; ti < heads[bk + 1]; ++ti) {
                            if (table[ti].fp64 < tfp) continue;
                            if (table[ti].fp64 > tfp) break;
                            // Check y >= max(R2) (which is pool[table[ti].idx[0]])
                            if (y < pool[table[ti].idx[0]]) continue;
                            std::vector<uint32_t> cl, cr;
                            cl.reserve(m);
                            cr.reserve(n);
                            for (uint32_t ax : anchors_lhs) cl.push_back(ax);
                            for (int q = 0; q < eff_m; ++q) cl.push_back(s1_b[q]);
                            for (uint32_t ax : anchors_rhs) cr.push_back(ax);
                            for (int q = 0; q < eff_d - 1; ++q) cr.push_back(s1_b[eff_m + q]);
                            cr.push_back(y);
                            for (int q = 0; q < eff_s2; ++q) cr.push_back(pool[table[ti].idx[q]]);

                            VerifiedSolution vsol;
                            if (canonicalize_and_verify(k, std::move(cl), std::move(cr), m, n, vsol)) {
                                std::lock_guard<std::mutex> lk(sol_mtx);
                                bool dup = false;
                                for (const auto& ex : found) if (ex == vsol) { dup = true; break; }
                                if (!dup) {
                                    found.push_back(vsol);
                                    std::cout << "  >>> [HUNTER ROUND " << rnd << "] NEW PRIMITIVE SOLUTION [H="
                                              << vsol.height() << "]: " << vsol.to_euler_string() << std::endl;
                                    std::ofstream ofs(out_file, std::ios::app);
                                    ofs << vsol.to_euler_string() << "\n";
                                }
                            }
                        }
                    }
                    return;
                }
                for (size_t i = start_ni; i < B; ++i) {
                    uint32_t y = pool[i];
                    const u256& yp = pow256[y];
                    if (yp >= rem) continue;
                    if (yp.mul_u64(rem_cnt) < rem) break;
                    s1_b[eff_m + nd] = y;
                    self_n(self_n, nd + 1, i, psum, nsum + yp, fp_acc - fp64[y]);
                }
            };

            auto rec_pos = [&](auto& self_p, int pd, size_t start_pi, const u256& psum, uint64_t fp_acc) -> void {
                if (pd == eff_m - 1) {
                    for (size_t i = start_pi; i < B; ++i) {
                        uint32_t x = pool[i];
                        u256 np = psum + pow256[x];
                        if (np <= anchor_rhs_sum) break;
                        s1_b[pd] = x;
                        uint64_t nfp = fp_acc + fp64[x];
                        if (eff_d == 0) {
                            size_t bk = static_cast<size_t>((nfp * FIB) >> shift);
                            for (uint32_t ti = heads[bk]; ti < heads[bk + 1]; ++ti) {
                                if (table[ti].fp64 < nfp) continue;
                                if (table[ti].fp64 > nfp) break;
                                std::vector<uint32_t> cl, cr;
                                cl.reserve(m);
                                cr.reserve(n);
                                for (uint32_t ax : anchors_lhs) cl.push_back(ax);
                                for (int q = 0; q < eff_m; ++q) cl.push_back(s1_b[q]);
                                for (uint32_t ax : anchors_rhs) cr.push_back(ax);
                                for (int q = 0; q < eff_s2; ++q) cr.push_back(pool[table[ti].idx[q]]);
                                VerifiedSolution vsol;
                                if (canonicalize_and_verify(k, std::move(cl), std::move(cr), m, n, vsol)) {
                                    std::lock_guard<std::mutex> lk(sol_mtx);
                                    bool dup = false;
                                    for (const auto& ex : found) if (ex == vsol) { dup = true; break; }
                                    if (!dup) {
                                        found.push_back(vsol);
                                        std::cout << "  >>> [HUNTER ROUND " << rnd << "] NEW PRIMITIVE SOLUTION [H="
                                                  << vsol.height() << "]: " << vsol.to_euler_string() << std::endl;
                                        std::ofstream ofs(out_file, std::ios::app);
                                        ofs << vsol.to_euler_string() << "\n";
                                    }
                                }
                            }
                        } else {
                            rec_neg(rec_neg, 0, 0, np, anchor_rhs_sum, nfp);
                        }
                    }
                    return;
                }
                for (size_t i = start_pi; i < B; ++i) {
                    uint32_t x = pool[i];
                    s1_b[pd] = x;
                    self_p(self_p, pd + 1, i, psum + pow256[x], fp_acc + fp64[x]);
                }
            };

            while (true) {
                size_t p0 = next_p0.fetch_add(1, std::memory_order_relaxed);
                if (p0 >= B) break;
                uint32_t x0 = pool[p0];
                s1_b[0] = x0;
                u256 p0_sum = anchor_lhs_sum + pow256[x0];
                uint64_t p0_fp = anchor_lhs_fp + fp64[x0];
                if (eff_m == 1) {
                    if (p0_sum > anchor_rhs_sum && eff_d > 0) {
                        rec_neg(rec_neg, 0, 0, p0_sum, anchor_rhs_sum, p0_fp);
                    }
                } else {
                    rec_pos(rec_pos, 1, p0, p0_sum, p0_fp);
                }
            }
        };
        {
            std::vector<std::thread> pworkers;
            for (unsigned t = 0; t < threads; ++t) pworkers.emplace_back(probe_worker);
            for (auto& th : pworkers) th.join();
        }

        if (rnd % 20 == 0) {
            std::cout << "  [HUNTER (" << k << "," << m << "," << n << ")] completed " << rnd
                      << " rounds (solutions so far: " << found.size() << ")" << std::endl;
        }
    }
    return 0;
}
