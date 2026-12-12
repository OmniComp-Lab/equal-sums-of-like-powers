#pragma once
#include "u256.hpp"
#include "eslp_verify.hpp"
#include "fermat_sig.hpp"
#include <vector>
#include <thread>
#include <mutex>
#include <atomic>
#include <algorithm>
#include <iostream>
#include <stdexcept>

namespace eslp {

// Compact 24-byte entry stored in sorted Side-2 table for 64-bit exact fingerprint matching.
// Note: bases[0] is ALWAYS stored as the LARGEST base of the R2 tuple so Side-1 can enforce y_{d-1} >= max(R2)!
struct __attribute__((packed)) TableEntry {
    uint64_t fp64;
    uint16_t bases[8];
};

struct SearchStats {
    uint64_t side2_tuples_built = 0;
    uint64_t side1_probes_tested = 0;
    uint64_t fp64_collisions = 0;
    uint64_t slice_overflow_retries = 0;
    std::vector<VerifiedSolution> solutions;
};

inline bool is_prime_u32(uint32_t n) {
    if (n < 2) return false;
    if (n % 2 == 0) return n == 2;
    for (uint32_t d = 3; d * d <= n; d += 2) {
        if (n % d == 0) return false;
    }
    return true;
}

inline uint32_t choose_slice_prime(int k, uint32_t min_slice, const std::vector<FermatModulus>& fmods) {
    if (min_slice <= 1) return 1;
    auto coprime_to_fermat = [&](uint32_t p) {
        for (const auto& fm : fmods) if (p == fm.p) return false;
        return true;
    };
    const uint32_t ideal_gcd = (k % 2 == 0) ? 2U : 1U;
    uint32_t best_p = 0;
    uint32_t best_gcd = UINT32_MAX;
    uint32_t limit = std::max(min_slice + 200U, min_slice * 2U);
    for (uint32_t p = std::max(3U, min_slice); p <= limit; ++p) {
        if (!is_prime_u32(p) || !coprime_to_fermat(p)) continue;
        uint32_t g = std::gcd(static_cast<uint32_t>(k), p - 1);
        if (g < best_gcd) {
            best_p = p;
            best_gcd = g;
            if (g <= ideal_gcd) break;
        }
    }
    if (best_p == 0) {
        uint32_t p = std::max(3U, min_slice);
        while (!is_prime_u32(p) || !coprime_to_fermat(p)) ++p;
        best_p = p;
    }
    return best_p;
}

class CpuMitmEngine {
public:
    CpuMitmEngine(int k, uint32_t H, size_t max_table_entries = 25'000'000, unsigned num_threads = 0)
        : k_(validate_ctor(k, H)),
          H_(H),
          max_table_entries_(std::max<size_t>(1, max_table_entries)),
          part_(k_, H_)
    {
        threads_ = (num_threads == 0) ? std::max(1U, std::thread::hardware_concurrency()) : num_threads;
        pow256_.resize(H_ + 1);
        fp64_.resize(H_ + 1);
        for (uint32_t x = 0; x <= H_; ++x) {
            pow256_[x] = u256::pow_u64(x, k_);
            fp64_[x] = pow256_[x].w[0];
        }
    }

    const BasePartition& partition() const { return part_; }

    SearchStats run_exhaustive(const std::vector<std::pair<int, int>>& mn_targets, bool verbose = true) {
        if (mn_targets.empty()) {
            throw std::invalid_argument("CpuMitmEngine::run_exhaustive requires non-empty mn_targets");
        }
        const int m0 = mn_targets[0].first;
        const int n0 = mn_targets[0].second;
        if (m0 < 1 || n0 < m0 || n0 > 16 || (m0 + n0) > 16) {
            throw std::invalid_argument("CpuMitmEngine::run_exhaustive requires 1 <= m <= n and m + n <= 16");
        }
        const int T = m0 + n0;
        const int s2 = T - (T / 2);
        if (T < 2 || T > 16 || s2 > 8 || !u256::fits_power_sum(H_, k_, static_cast<uint64_t>(T))) {
            throw std::invalid_argument("CpuMitmEngine::run_exhaustive violates T <= 16 or (m+n)*H^k < 2^256");
        }
        for (const auto& [tm, tn] : mn_targets) {
            if (tm < 1 || tn < tm || tn > 16 || (tm + tn) != T) {
                throw std::invalid_argument("CpuMitmEngine::run_exhaustive requires 1 <= tm <= tn and uniform tm + tn == T");
            }
        }
        GroupedSchedule sched = build_mitm_schedule(part_, mn_targets);

        if (verbose) {
            std::cout << "[CPU-MITM] k=" << k_ << " H=" << H_
                      << " | Fermat moduli=" << part_.moduli.size()
                      << " (" << part_.num_types << " base buckets)"
                      << " | conservation classes=" << sched.classes.size()
                      << " (R2 multisets=" << sched.total_r2_multisets
                      << ", S1 tasks=" << sched.total_s1_tasks << ")"
                      << " | threads=" << threads_ << "\n";
        }

        SearchStats total_stats;
        std::mutex sol_mtx;
        std::atomic<uint64_t> tot_s2{0}, tot_s1{0}, tot_col{0}, tot_retry{0};

        auto record_solution = [&](int m, int n, std::vector<uint32_t>&& cl, std::vector<uint32_t>&& cr) {
            VerifiedSolution vsol;
            if (canonicalize_and_verify(k_, std::move(cl), std::move(cr), m, n, vsol)) {
                std::lock_guard<std::mutex> lk(sol_mtx);
                for (const auto& existing : total_stats.solutions) {
                    if (existing == vsol) return;
                }
                total_stats.solutions.push_back(vsol);
                if (verbose) {
                    std::cout << "  >>> FOUND PRIMITIVE SOLUTION [H=" << vsol.height() << "]: "
                              << vsol.to_euler_string() << std::endl;
                }
            }
        };

        auto run_single_slice = [&](const ConservationClass& cls,
                                    uint32_t p_slice,
                                    uint32_t sl,
                                    const std::vector<uint32_t>* rem_x_ptr,
                                    const std::vector<std::vector<std::vector<uint32_t>>>* inv_ptr,
                                    std::vector<TableEntry>& table,
                                    std::vector<uint32_t>& radix_heads,
                                    uint64_t& local_s2,
                                    uint64_t& local_s1,
                                    uint64_t& local_col) -> bool
        {
            table.clear();
            bool hit_cap = false;
            u256 actual_min_s2(UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX);
            u256 actual_max_s2(0);

            // 1. Build unified Side-2 table across all R2 multisets in this ConservationClass!
            for (const auto& r2_types : cls.r2_multisets) {
                uint32_t cur_bases[8] = {0};

                auto push_r2_entry = [&](uint32_t b_last, uint64_t fp_val) {
                    TableEntry te{};
                    te.fp64 = fp_val;
                    // Put max base into te.bases[0] for O(1) y_{d-1} >= max(R2) check!
                    uint16_t b0 = static_cast<uint16_t>(b_last);
                    for (int q = 0; q < s2 - 1; ++q) {
                        uint16_t bq = static_cast<uint16_t>(cur_bases[q]);
                        if (bq > b0) std::swap(bq, b0);
                        te.bases[q + 1] = bq;
                    }
                    te.bases[0] = b0;
                    table.push_back(te);
                };

                auto enum_r2 = [&](auto& self, int idx, size_t start_pos, const u256& sum_acc,
                                   uint64_t fp_acc, uint32_t rem_acc) -> void {
                    if (hit_cap) return;
                    const uint8_t tau = r2_types[idx];
                    const auto& bvec = part_.buckets[tau];

                    if (idx == s2 - 1) {
                        if (p_slice == 1) {
                            const size_t n_b = bvec.size();
                            if (start_pos >= n_b) return;
                            if (table.size() + (n_b - start_pos) > max_table_entries_) {
                                hit_cap = true;
                                return;
                            }
                            u256 hi_s = sum_acc + pow256_[bvec[start_pos]];
                            u256 lo_s = sum_acc + pow256_[bvec[n_b - 1]];
                            if (hi_s > actual_max_s2) actual_max_s2 = hi_s;
                            if (lo_s < actual_min_s2) actual_min_s2 = lo_s;
                            for (size_t pos = start_pos; pos < n_b; ++pos) {
                                uint32_t b = bvec[pos];
                                push_r2_entry(b, fp_acc + fp64_[b]);
                            }
                        } else {
                            uint32_t req = (sl + p_slice - rem_acc) % p_slice;
                            const auto& vec = (*inv_ptr)[tau][req];
                            if (vec.empty()) return;
                            uint32_t upper_val = (start_pos == 0) ? H_ : bvec[start_pos];
                            auto it = (upper_val >= vec.front())
                                ? vec.begin()
                                : std::lower_bound(vec.begin(), vec.end(), upper_val, std::greater<uint32_t>());
                            if (it == vec.end()) return;
                            u256 hi_s = sum_acc + pow256_[*it];
                            u256 lo_s = sum_acc + pow256_[vec.back()];
                            if (hi_s > actual_max_s2) actual_max_s2 = hi_s;
                            if (lo_s < actual_min_s2) actual_min_s2 = lo_s;
                            for (; it != vec.end(); ++it) {
                                if (table.size() >= max_table_entries_) {
                                    hit_cap = true;
                                    return;
                                }
                                push_r2_entry(*it, fp_acc + fp64_[*it]);
                            }
                        }
                        return;
                    }

                    const bool next_same = (r2_types[idx + 1] == tau);
                    const size_t n_b = bvec.size();
                    for (size_t pos = start_pos; pos < n_b; ++pos) {
                        uint32_t b = bvec[pos];
                        cur_bases[idx] = b;
                        uint32_t nxt_rem = (p_slice == 1) ? 0U : ((rem_acc + (*rem_x_ptr)[b]) % p_slice);
                        self(self, idx + 1, next_same ? pos : 0, sum_acc + pow256_[b], fp_acc + fp64_[b], nxt_rem);
                        if (hit_cap) return;
                    }
                };

                enum_r2(enum_r2, 0, 0, u256(0), 0ULL, 0U);
                if (hit_cap) return false;
            }

            if (table.empty()) return true;
            local_s2 += table.size();

            // Sort by Fibonacci-scrambled prefix bucket, then by exact fp64
            constexpr uint64_t FIB_MUL = 0x9E3779B97F4A7C15ULL;
            int dir_bits = 8;
            while ((1ULL << dir_bits) < table.size() && dir_bits < 22) ++dir_bits;
            const size_t dir_size = 1ULL << dir_bits;
            const int shift = 64 - dir_bits;

            std::sort(table.begin(), table.end(), [shift](const TableEntry& a, const TableEntry& b) {
                uint64_t ha = (a.fp64 * FIB_MUL) >> shift;
                uint64_t hb = (b.fp64 * FIB_MUL) >> shift;
                return (ha != hb) ? (ha < hb) : (a.fp64 < b.fp64);
            });

            // 2A. If symmetric (m == n == s2) is requested, detect all equal-fp64 runs right inside `table` in ONE linear scan!
            if (cls.check_symmetric_mm) {
                size_t i = 0;
                const size_t tsz = table.size();
                while (i < tsz) {
                    size_t j = i + 1;
                    while (j < tsz && table[j].fp64 == table[i].fp64) ++j;
                    if (j - i >= 2) {
                        for (size_t u = i; u < j; ++u) {
                            for (size_t v = u + 1; v < j; ++v) {
                                ++local_col;
                                std::vector<uint32_t> cl(s2), cr(s2);
                                for (int q = 0; q < s2; ++q) {
                                    cl[q] = table[u].bases[q];
                                    cr[q] = table[v].bases[q];
                                }
                                record_solution(s2, s2, std::move(cl), std::move(cr));
                            }
                        }
                    }
                    i = j;
                }
            }

            if (cls.s1_tasks.empty()) return true;

            radix_heads.assign(dir_size + 1, 0U);
            for (const auto& te : table) {
                size_t bk = static_cast<size_t>((te.fp64 * FIB_MUL) >> shift);
                radix_heads[bk + 1]++;
            }
            for (size_t bk = 0; bk < dir_size; ++bk) {
                radix_heads[bk + 1] += radix_heads[bk];
            }

            // 2B. Probe asymmetric Side-1 tasks (m < n) using Top-d RHS Narrow-Strip Bound!
            for (const auto& task : cls.s1_tasks) {
                const int m = task.m;
                const int n = task.n;
                const int d = static_cast<int>(task.r1_types.size());
                const int s1 = m + d;
                uint32_t s1_bases[8] = {0};

                u256 max_rem_pos[9] = {};
                for (int i = m - 1; i >= 0; --i) {
                    uint32_t bmax = part_.buckets[task.lhs_types[i]].front();
                    max_rem_pos[i] = max_rem_pos[i + 1] + pow256_[bmax];
                }
                if (max_rem_pos[0] < actual_min_s2) continue;

                auto probe_hit = [&](uint32_t x_last, uint64_t target_fp) {
                    ++local_s1;
                    size_t bk = static_cast<size_t>((target_fp * FIB_MUL) >> shift);
                    uint32_t lo = radix_heads[bk], hi = radix_heads[bk + 1];
                    for (uint32_t idx_t = lo; idx_t < hi; ++idx_t) {
                        uint64_t tfp = table[idx_t].fp64;
                        if (tfp < target_fp) continue;
                        if (tfp > target_fp) break;
                        // Enforce y_{d-1} >= max(R2) (where table[idx_t].bases[0] == max(R2)) when d > 0!
                        if (d > 0 && x_last < table[idx_t].bases[0]) continue;
                        ++local_col;
                        s1_bases[s1 - 1] = x_last;
                        std::vector<uint32_t> cand_lhs(m), cand_rhs(n);
                        for (int i = 0; i < m; ++i) cand_lhs[i] = s1_bases[i];
                        for (int i = 0; i < d; ++i) cand_rhs[i] = s1_bases[m + i];
                        for (int i = 0; i < s2; ++i) cand_rhs[d + i] = table[idx_t].bases[i];
                        record_solution(m, n, std::move(cand_lhs), std::move(cand_rhs));
                    }
                };

                // Recursive Side-1 enumerator:
                // - indices [0 .. m-1]: positive LHS bases (sorted within each type via start_pos)
                // - indices [m .. m+d-1]: negative Top-d RHS bases y_0 >= y_1 >= ... >= y_{d-1} >= max(R2)!
                auto enum_s1 = [&](auto& self, int idx, size_t start_pos, uint32_t prev_neg_val,
                                   const u256& pos_sum, const u256& neg_sum,
                                   uint64_t fp_acc, uint32_t rem_acc) -> void {
                    const bool is_neg = (idx >= m);
                    const uint8_t tau = is_neg ? task.r1_types[idx - m] : task.lhs_types[idx];
                    const auto& bvec = part_.buckets[tau];
                    const size_t n_b = bvec.size();

                    if (!is_neg) {
                        if (start_pos >= n_b) return;
                        if (pos_sum + max_rem_pos[idx] < actual_min_s2) return;

                        if (idx == s1 - 1) {
                            // d == 0 case (e.g. T = 2*m + 1 where m == s1, n == s1 + 1):
                            if (pos_sum > actual_max_s2) return;
                            u256 max_x_pow = actual_max_s2 - pos_sum;
                            bool has_min = (actual_min_s2 > pos_sum);
                            u256 min_x_pow = has_min ? (actual_min_s2 - pos_sum) : u256(0);

                            if (p_slice == 1) {
                                size_t lo_p = start_pos;
                                if (pow256_[bvec[lo_p]] > max_x_pow) {
                                    size_t l = start_pos, r = n_b;
                                    while (l < r) {
                                        size_t mid = (l + r) >> 1;
                                        if (pow256_[bvec[mid]] > max_x_pow) l = mid + 1;
                                        else r = mid;
                                    }
                                    lo_p = l;
                                }
                                for (size_t pos = lo_p; pos < n_b; ++pos) {
                                    uint32_t x = bvec[pos];
                                    if (has_min && pow256_[x] < min_x_pow) break;
                                    probe_hit(x, fp_acc + fp64_[x]);
                                }
                            } else {
                                uint32_t req = (sl + p_slice - rem_acc) % p_slice;
                                const auto& vec = (*inv_ptr)[tau][req];
                                if (vec.empty()) return;
                                uint32_t upper_val = (start_pos == 0) ? H_ : bvec[start_pos];
                                auto it = (upper_val >= vec.front())
                                    ? vec.begin()
                                    : std::lower_bound(vec.begin(), vec.end(), upper_val, std::greater<uint32_t>());
                                for (; it != vec.end(); ++it) {
                                    uint32_t x = *it;
                                    if (pow256_[x] > max_x_pow) continue;
                                    if (has_min && pow256_[x] < min_x_pow) break;
                                    probe_hit(x, fp_acc + fp64_[x]);
                                }
                            }
                            return;
                        }

                        const bool next_is_pos = ((idx + 1) < m);
                        const bool next_same = next_is_pos && (task.lhs_types[idx + 1] == tau);
                        for (size_t pos = start_pos; pos < n_b; ++pos) {
                            uint32_t x = bvec[pos];
                            if (pos_sum + pow256_[x] + max_rem_pos[idx + 1] < actual_min_s2) break;
                            u256 np = pos_sum + pow256_[x];
                            if (d == 0 && np > actual_max_s2) continue;
                            s1_bases[idx] = x;
                            uint32_t nr = (p_slice == 1) ? 0U : ((rem_acc + (*rem_x_ptr)[x]) % p_slice);
                            self(self, idx + 1, next_same ? pos : 0, H_, np, neg_sum, fp_acc + fp64_[x], nr);
                        }
                        return;
                    }

                    // Negative variable y_j (j = idx - m in 0 .. d-1), representing the (j+1)-th largest RHS base!
                    // Exact narrow-strip bounds:
                    //   rem_sum = pos_sum - neg_sum
                    //   1) y_j <= prev_neg_val (since y_0 >= y_1 >= ... >= y_{d-1})
                    //   2) If idx == s1 - 1: y_j^k <= rem_sum - actual_min_s2, else y_j^k < rem_sum
                    //   3) (n - j) * y_j^k >= rem_sum  (since all remaining n - j RHS terms are <= y_j!)
                    //   4) If idx == s1 - 1 and rem_sum > actual_max_s2: y_j^k >= rem_sum - actual_max_s2
                    const int j = idx - m;
                    const uint64_t rem_rhs_cnt = static_cast<uint64_t>(n - j);
                    if (pos_sum <= neg_sum) return;
                    u256 rem_sum = pos_sum - neg_sum;
                    if (idx == s1 - 1 && rem_sum < actual_min_s2) return;

                    u256 max_y_pow = (idx == s1 - 1) ? (rem_sum - actual_min_s2) : (rem_sum - u256(1));

                    if (idx == s1 - 1) {
                        bool has_table_min = (rem_sum > actual_max_s2);
                        u256 table_min_pow = has_table_min ? (rem_sum - actual_max_s2) : u256(0);

                        if (p_slice == 1) {
                            // Binary search in descending bvec for first y <= prev_neg_val AND pow256_[y] <= max_y_pow
                            size_t l = 0, r = n_b;
                            while (l < r) {
                                size_t mid = (l + r) >> 1;
                                uint32_t y = bvec[mid];
                                if (y > prev_neg_val || pow256_[y] > max_y_pow) l = mid + 1;
                                else r = mid;
                            }
                            for (size_t pos = l; pos < n_b; ++pos) {
                                uint32_t y = bvec[pos];
                                const u256& yp = pow256_[y];
                                if (yp.mul_u64(rem_rhs_cnt) < rem_sum) break; // Top-d narrow-strip early break!
                                if (has_table_min && yp < table_min_pow) break;
                                probe_hit(y, fp_acc - fp64_[y]);
                            }
                        } else {
                            uint32_t req = (rem_acc + p_slice - sl) % p_slice;
                            const auto& vec = (*inv_ptr)[tau][req];
                            if (vec.empty()) return;
                            size_t l = 0, r = vec.size();
                            while (l < r) {
                                size_t mid = (l + r) >> 1;
                                uint32_t y = vec[mid];
                                if (y > prev_neg_val || pow256_[y] > max_y_pow) l = mid + 1;
                                else r = mid;
                            }
                            for (size_t pos = l; pos < vec.size(); ++pos) {
                                uint32_t y = vec[pos];
                                const u256& yp = pow256_[y];
                                if (yp.mul_u64(rem_rhs_cnt) < rem_sum) break;
                                if (has_table_min && yp < table_min_pow) break;
                                probe_hit(y, fp_acc - fp64_[y]);
                            }
                        }
                        return;
                    }

                    // Intermediate negative variable j < d - 1
                    size_t l = 0, r = n_b;
                    while (l < r) {
                        size_t mid = (l + r) >> 1;
                        uint32_t y = bvec[mid];
                        if (y > prev_neg_val || pow256_[y] > max_y_pow) l = mid + 1;
                        else r = mid;
                    }
                    for (size_t pos = l; pos < n_b; ++pos) {
                        uint32_t y = bvec[pos];
                        const u256& yp = pow256_[y];
                        if (yp.mul_u64(rem_rhs_cnt) < rem_sum) break;
                        s1_bases[idx] = y;
                        uint32_t nr = (p_slice == 1) ? 0U : ((rem_acc + p_slice - (*rem_x_ptr)[y]) % p_slice);
                        self(self, idx + 1, 0, y, pos_sum, neg_sum + yp, fp_acc - fp64_[y], nr);
                    }
                };

                enum_s1(enum_s1, 0, 0, H_, u256(0), u256(0), 0ULL, 0U);
            }
            return true;
        };

        std::vector<size_t> large_indices, small_indices;
        for (size_t ci = 0; ci < sched.classes.size(); ++ci) {
            if (sched.classes[ci].est_r2_tuples > static_cast<double>(max_table_entries_) * 0.70) {
                large_indices.push_back(ci);
            } else {
                small_indices.push_back(ci);
            }
        }

        // Phase A: Small/medium classes fitting in a single table (class-parallel across threads)
        if (!small_indices.empty()) {
            std::atomic<size_t> next_ci{0};
            std::mutex retry_mtx;
            auto class_worker = [&]() {
                std::vector<TableEntry> table;
                std::vector<uint32_t> radix_heads;
                uint64_t ls2 = 0, ls1 = 0, lcol = 0;
                while (true) {
                    size_t idx = next_ci.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= small_indices.size()) break;
                    size_t ci = small_indices[idx];
                    if (!run_single_slice(sched.classes[ci], 1U, 0U, nullptr, nullptr, table, radix_heads, ls2, ls1, lcol)) {
                        tot_retry.fetch_add(1, std::memory_order_relaxed);
                        std::lock_guard<std::mutex> lk(retry_mtx);
                        large_indices.push_back(ci);
                    }
                }
                tot_s2.fetch_add(ls2, std::memory_order_relaxed);
                tot_s1.fetch_add(ls1, std::memory_order_relaxed);
                tot_col.fetch_add(lcol, std::memory_order_relaxed);
            };
            unsigned nt = std::min<unsigned>(threads_, static_cast<unsigned>(small_indices.size()));
            if (nt <= 1) class_worker();
            else {
                std::vector<std::thread> pool;
                for (unsigned t = 0; t < nt; ++t) pool.emplace_back(class_worker);
                for (auto& th : pool) th.join();
            }
        }

        // Phase B: Sliced large classes (slice-parallel across threads + overflow re-slicing)
        for (size_t ci : large_indices) {
            const auto& cls = sched.classes[ci];
            uint32_t min_sl = std::max(2U, static_cast<uint32_t>(std::ceil(cls.est_r2_tuples / (max_table_entries_ * 0.65))));
            uint32_t p_slice = choose_slice_prime(k_, min_sl, part_.moduli);

            bool done = false;
            while (!done) {
                std::vector<uint32_t> rem_x(H_ + 1, 0);
                for (uint32_t x = 1; x <= H_; ++x) {
                    rem_x[x] = static_cast<uint32_t>(pow256_[x].mod_u64(p_slice));
                }
                std::vector<std::vector<std::vector<uint32_t>>> inv(
                    part_.num_types, std::vector<std::vector<uint32_t>>(p_slice));
                for (uint32_t tau = 0; tau < part_.num_types; ++tau) {
                    for (uint32_t x : part_.buckets[tau]) inv[tau][rem_x[x]].push_back(x);
                }

                std::atomic<bool> ovf{false};
                std::atomic<uint32_t> next_sl{0};
                uint64_t attempt_s2 = 0, attempt_s1 = 0, attempt_col = 0;
                std::mutex stat_mtx;

                auto slice_worker = [&]() {
                    std::vector<TableEntry> table;
                    std::vector<uint32_t> radix_heads;
                    uint64_t ls2 = 0, ls1 = 0, lcol = 0;
                    while (!ovf.load(std::memory_order_relaxed)) {
                        uint32_t sl = next_sl.fetch_add(1, std::memory_order_relaxed);
                        if (sl >= p_slice) break;
                        if (!run_single_slice(cls, p_slice, sl, &rem_x, &inv, table, radix_heads, ls2, ls1, lcol)) {
                            ovf.store(true, std::memory_order_relaxed);
                            break;
                        }
                    }
                    std::lock_guard<std::mutex> lk(stat_mtx);
                    attempt_s2 += ls2;
                    attempt_s1 += ls1;
                    attempt_col += lcol;
                };

                unsigned nt = std::min<unsigned>(threads_, p_slice);
                if (nt <= 1) slice_worker();
                else {
                    std::vector<std::thread> pool;
                    for (unsigned t = 0; t < nt; ++t) pool.emplace_back(slice_worker);
                    for (auto& th : pool) th.join();
                }

                if (ovf.load()) {
                    tot_retry.fetch_add(1, std::memory_order_relaxed);
                    uint32_t new_p = choose_slice_prime(k_, p_slice * 2U + 1U, part_.moduli);
                    if (verbose) {
                        std::cout << "  [OVERFLOW-GUARD] Class hit cap (" << max_table_entries_
                                  << "); refining P_slice " << p_slice << " -> " << new_p << " (zero drops)\n";
                    }
                    p_slice = new_p;
                } else {
                    tot_s2.fetch_add(attempt_s2, std::memory_order_relaxed);
                    tot_s1.fetch_add(attempt_s1, std::memory_order_relaxed);
                    tot_col.fetch_add(attempt_col, std::memory_order_relaxed);
                    done = true;
                }
            }
        }

        total_stats.side2_tuples_built = tot_s2.load();
        total_stats.side1_probes_tested = tot_s1.load();
        total_stats.fp64_collisions = tot_col.load();
        total_stats.slice_overflow_retries = tot_retry.load();

        std::sort(total_stats.solutions.begin(), total_stats.solutions.end(),
            [](const VerifiedSolution& a, const VerifiedSolution& b) {
                return a.height() < b.height();
            });
        return total_stats;
    }

private:
    static int validate_ctor(int k, uint32_t H) {
        if (k < 2 || H < 2 || H > 65535 || !u256::fits_power_sum(H, k, 1ULL)) {
            throw std::invalid_argument("CpuMitmEngine requires k >= 2, 2 <= H <= 65535, and H^k < 2^256");
        }
        return k;
    }

    int k_;
    uint32_t H_;
    size_t max_table_entries_;
    unsigned threads_;
    BasePartition part_;
    std::vector<u256> pow256_;
    std::vector<uint64_t> fp64_;
};

} // namespace eslp
