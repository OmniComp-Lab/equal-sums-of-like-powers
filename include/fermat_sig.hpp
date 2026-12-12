#pragma once
#include <cstdint>
#include <vector>
#include <array>
#include <map>
#include <set>
#include <algorithm>
#include <cmath>
#include <cassert>

namespace eslp {

struct FermatModulus {
    uint32_t p; // prime
    uint32_t q; // prime power modulus p^e such that p|x => x^k == 0 (mod q) and p∤x => x^k == 1 (mod q)
};

// Automatically discovers and exhaustively verifies {0,1}-valued Fermat prime-power moduli for exponent k.
inline std::vector<FermatModulus> discover_fermat_moduli(int k, size_t max_primes = 4) {
    struct Cand { uint32_t p; uint32_t q; };
    const Cand cands[] = {
        {2, 64}, {2, 32}, {2, 16}, {2, 8}, {2, 4}, {2, 2},
        {3, 27}, {3, 9},  {3, 3},
        {5, 25}, {5, 5},
        {7, 49}, {7, 7},
        {11, 11}, {13, 13}, {17, 17}, {19, 19}, {23, 23}, {29, 29}, {31, 31}, {37, 37}
    };

    auto pow_mod = [](uint64_t base, int exp, uint64_t mod) {
        uint64_t res = 1 % mod;
        uint64_t b = base % mod;
        int e = exp;
        while (e > 0) {
            if (e & 1) res = (res * b) % mod;
            b = (b * b) % mod;
            e >>= 1;
        }
        return res;
    };

    std::vector<FermatModulus> all_valid;
    std::set<uint32_t> used_p;
    for (const auto& c : cands) {
        if (used_p.count(c.p)) continue;
        bool ok = true;
        for (uint32_t x = 0; x < c.q; ++x) {
            uint64_t r = pow_mod(x, k, c.q);
            uint64_t expected = (x % c.p == 0) ? 0ULL : 1ULL;
            if (r != expected) {
                ok = false;
                break;
            }
        }
        if (ok) {
            all_valid.push_back({c.p, c.q});
            used_p.insert(c.p);
        }
    }
    // Largest q first gives non-wrapping exact equality and rarest forced-multiple buckets
    std::sort(all_valid.begin(), all_valid.end(), [](const FermatModulus& a, const FermatModulus& b) {
        return (a.q != b.q) ? (a.q > b.q) : (a.p > b.p);
    });
    if (all_valid.size() > max_primes) all_valid.resize(max_primes);
    return all_valid;
}

// Partitions [1, H] into 2^r mutually disjoint descending lists by Fermat divisibility bitmask.
struct BasePartition {
    int k;
    uint32_t H;
    std::vector<FermatModulus> moduli;
    uint32_t num_types;
    // buckets[tau] holds bases in [1, H] with signature tau, sorted DESCENDING.
    std::vector<std::vector<uint32_t>> buckets;

    BasePartition(int k_, uint32_t H_, size_t max_primes = 4)
        : k(k_), H(H_), moduli(discover_fermat_moduli(k_, max_primes))
    {
        num_types = 1U << moduli.size();
        buckets.resize(num_types);
        for (uint32_t x = H; x >= 1; --x) {
            uint32_t mask = 0;
            for (size_t j = 0; j < moduli.size(); ++j) {
                if (x % moduli[j].p != 0) {
                    mask |= (1U << j);
                }
            }
            buckets[mask].push_back(x);
            if (x == 1) break;
        }
    }

    std::vector<uint32_t> compute_sig(const std::vector<uint8_t>& types) const {
        std::vector<uint32_t> rem(moduli.size(), 0U);
        for (uint8_t t : types) {
            for (size_t j = 0; j < moduli.size(); ++j) {
                if ((t >> j) & 1U) rem[j] = (rem[j] + 1U) % moduli[j].q;
            }
        }
        return rem;
    }
};

// Side-1 probe task for m < n (or m == n when asymmetric):
// Evaluates sum_{x in L} x^k - sum_{j=0..d-1} y_j^k where y_0 >= y_1 >= ... >= y_{d-1} >= max(R2)!
struct Side1Task {
    int m;
    int n;
    std::vector<uint8_t> lhs_types; // sorted non-decreasing, length m
    std::vector<uint8_t> r1_types;  // ORDERED sequence of types (y_0 >= ... >= y_{d-1}), length d = s1 - m
};

// A ConservationClass groups ALL R2 multisets and ALL Side1Tasks sharing the exact same
// modular residue vector s_vec = sig(R2) == (sig(L) - sig(R1)) mod q!
// Every R2 tuple in [1, H]^{s2} is built AT MOST ONCE across the entire search,
// and every Side-1 tuple is probed AT MOST ONCE!
struct ConservationClass {
    std::vector<uint32_t> sig_vec;
    std::vector<std::vector<uint8_t>> r2_multisets; // each sorted non-decreasing, length s2
    std::vector<Side1Task> s1_tasks;                // only for m < n; m == n uses direct self-collision on Side-2!
    bool check_symmetric_mm = false;                // true if (s2, s2) [i.e. m == n == s2] is among targets
    double est_r2_tuples = 0.0;
    double est_s1_tuples = 0.0;
};

struct GroupedSchedule {
    std::vector<ConservationClass> classes;
    size_t total_r2_multisets = 0;
    size_t total_s1_tasks = 0;
};

// Enumerates all non-decreasing type multisets of length len over non-empty buckets.
inline void gen_type_multisets(
    const BasePartition& part,
    int len,
    uint8_t start_t,
    std::vector<uint8_t>& cur,
    std::vector<std::vector<uint8_t>>& out)
{
    if (static_cast<int>(cur.size()) == len) {
        out.push_back(cur);
        return;
    }
    for (uint32_t t = start_t; t < part.num_types; ++t) {
        if (part.buckets[t].empty()) continue;
        cur.push_back(static_cast<uint8_t>(t));
        gen_type_multisets(part, len, static_cast<uint8_t>(t), cur, out);
        cur.pop_back();
    }
}

// Enumerates all ORDERED type sequences of length len over non-empty buckets (for y_0 >= ... >= y_{d-1}).
inline void gen_ordered_type_seqs(
    const BasePartition& part,
    int len,
    std::vector<uint8_t>& cur,
    std::vector<std::vector<uint8_t>>& out)
{
    if (static_cast<int>(cur.size()) == len) {
        out.push_back(cur);
        return;
    }
    for (uint32_t t = 0; t < part.num_types; ++t) {
        if (part.buckets[t].empty()) continue;
        cur.push_back(static_cast<uint8_t>(t));
        gen_ordered_type_seqs(part, len, cur, out);
        cur.pop_back();
    }
}

inline double count_multiset_tuples(const BasePartition& part, const std::vector<uint8_t>& types) {
    double prod = 1.0;
    size_t i = 0;
    while (i < types.size()) {
        size_t j = i + 1;
        while (j < types.size() && types[j] == types[i]) ++j;
        size_t mult = j - i;
        size_t bsz = part.buckets[types[i]].size();
        if (bsz == 0) return 0.0;
        for (size_t c = 1; c <= mult; ++c) {
            prod *= static_cast<double>(bsz + c - 1) / static_cast<double>(c);
        }
        i = j;
    }
    return prod;
}

inline double count_ordered_decreasing_tuples(const BasePartition& part, const std::vector<uint8_t>& seq) {
    if (seq.empty()) return 1.0;
    double prod = 1.0;
    for (uint8_t t : seq) prod *= static_cast<double>(part.buckets[t].size());
    // Decreasing constraint y_0 >= ... >= y_{d-1} divides volume by d!
    for (size_t c = 2; c <= seq.size(); ++c) prod /= static_cast<double>(c);
    return prod;
}

inline GroupedSchedule build_mitm_schedule(
    const BasePartition& part,
    const std::vector<std::pair<int, int>>& mn_targets)
{
    GroupedSchedule sched;
    if (mn_targets.empty()) return sched;
    const int T = mn_targets[0].first + mn_targets[0].second;
    const int s1 = T / 2;
    const int s2 = T - s1;
    const size_t nmod = part.moduli.size();

    // 1. Group all Side-2 sorted multisets of length s2 by conservation signature sig(R2)
    std::vector<std::vector<uint8_t>> all_r2;
    {
        std::vector<uint8_t> tmp;
        gen_type_multisets(part, s2, 0, tmp, all_r2);
    }

    std::map<std::vector<uint32_t>, ConservationClass> by_sig;
    for (const auto& r2 : all_r2) {
        double cnt = count_multiset_tuples(part, r2);
        if (cnt == 0.0) continue;
        auto sv = part.compute_sig(r2);
        auto& cls = by_sig[sv];
        if (cls.sig_vec.empty()) cls.sig_vec = sv;
        cls.r2_multisets.push_back(r2);
        cls.est_r2_tuples += cnt;
    }

    // 2. Attach matching Side-1 tasks for each (m, n) target
    for (auto [m, n] : mn_targets) {
        assert(m >= 1 && m <= n && m + n == T);
        if (m == n) {
            // m == n == s1 == s2: every solution is a self-collision inside the SAME ConservationClass!
            // Skip only the all-zero signature when every q_j > 0? Wait: even if sig_vec == 0, could wrap-around
            // (e.g. m >= q_j) give a primitive solution? Yes if m >= q_j! Only skip if for some j, m < q_j and sig_vec[j] == 0
            // (which forces 0 coprime bases on BOTH sides -> all 2m bases divisible by p_j -> imprimitive!).
            for (auto& [sv, cls] : by_sig) {
                bool forced_imprim = false;
                for (size_t j = 0; j < nmod; ++j) {
                    if (static_cast<uint32_t>(m) < part.moduli[j].q && sv[j] == 0U) {
                        forced_imprim = true;
                        break;
                    }
                }
                if (!forced_imprim) cls.check_symmetric_mm = true;
            }
            continue;
        }

        const int d = s1 - m;
        std::vector<std::vector<uint8_t>> lhs_list, r1_seqs;
        {
            std::vector<uint8_t> tmp;
            gen_type_multisets(part, m, 0, tmp, lhs_list);
            tmp.clear();
            gen_ordered_type_seqs(part, d, tmp, r1_seqs);
        }

        for (const auto& L : lhs_list) {
            double cnt_L = count_multiset_tuples(part, L);
            if (cnt_L == 0.0) continue;
            auto sig_L = part.compute_sig(L);

            for (const auto& R1 : r1_seqs) {
                auto sig_R1 = part.compute_sig(R1);
                std::vector<uint32_t> req_s2_sig(nmod, 0U);
                bool impossible = false;
                for (size_t j = 0; j < nmod; ++j) {
                    uint32_t q = part.moduli[j].q;
                    req_s2_sig[j] = (sig_L[j] + q - sig_R1[j]) % q;
                    // If n < q (no wrap-around on RHS) and sig_L[j] < sig_R1[j], impossible!
                    if (static_cast<uint32_t>(n) < q && static_cast<uint32_t>(m) < q) {
                        if (sig_L[j] < sig_R1[j]) { impossible = true; break; }
                        // Also if sig_L[j] == 0, then ALL m+n bases are divisible by p_j -> imprimitive!
                        if (sig_L[j] == 0U) { impossible = true; break; }
                    }
                }
                if (impossible) continue;

                auto it = by_sig.find(req_s2_sig);
                if (it == by_sig.end()) continue;

                double cnt_R1 = count_ordered_decreasing_tuples(part, R1);
                // Narrow-strip factor ~(1 - (1/(n))^{1/k})^d reduces effective R1 probes by ~5x-20x
                it->second.s1_tasks.push_back(Side1Task{m, n, L, R1});
                it->second.est_s1_tuples += cnt_L * cnt_R1 * 0.20;
            }
        }
    }

    // Keep only classes that have at least one active query (check_symmetric_mm or non-empty s1_tasks)
    for (auto& [sv, cls] : by_sig) {
        if (!cls.check_symmetric_mm && cls.s1_tasks.empty()) continue;
        sched.total_r2_multisets += cls.r2_multisets.size();
        sched.total_s1_tasks += cls.s1_tasks.size();
        sched.classes.push_back(std::move(cls));
    }

    std::sort(sched.classes.begin(), sched.classes.end(),
              [](const ConservationClass& a, const ConservationClass& b) {
                  return (a.est_r2_tuples + a.est_s1_tuples) > (b.est_r2_tuples + b.est_s1_tuples);
              });
    return sched;
}

} // namespace eslp
