// src/deeplll_descent.cpp
// Multi-threaded Ellipsoidal Schnorr-Euchner DeepLLL + Known/Coset Starts +
// Childers (2026) Multi-Weight Greedy Descent (Alg. 1) & Pool Combination (Alg. 2).
// Every candidate identity is verified in exact 256-bit unsigned integer arithmetic (u256).

#include "u256.hpp"
#include "eslp_verify.hpp"
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstring>
#include <exception>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace eslp;

// Canonicalize sign of relation vector (first nonzero entry > 0) and divide by content gcd
static bool normalize_relation(std::vector<int16_t>& v) {
    int g = 0;
    int first_sign = 0;
    for (int16_t x : v) {
        if (x != 0) {
            if (first_sign == 0) first_sign = (x > 0) ? 1 : -1;
            g = std::gcd(g, static_cast<int>(std::abs(x)));
        }
    }
    if (first_sign == 0) return false;
    int div = g * first_sign;
    for (int16_t& x : v) x = static_cast<int16_t>(x / div);
    return true;
}

static bool normalize_relation32(std::vector<int32_t>& v) {
    int g = 0;
    int first_sign = 0;
    for (int32_t x : v) {
        if (x != 0) {
            if (first_sign == 0) first_sign = (x > 0) ? 1 : -1;
            g = std::gcd(g, static_cast<int>(std::abs(x)));
        }
    }
    if (first_sign == 0) return false;
    int div = g * first_sign;
    for (int32_t& x : v) x /= div;
    return true;
}

// Parse "(k,a,b) lhs=rhs" line; returns true if parsed and matches target_k
struct ParsedIdentity {
    int k = 0;
    std::vector<std::pair<uint32_t, int32_t>> lhs, rhs;
    uint32_t max_base = 0;
};

static bool parse_euler_line(const std::string& line, ParsedIdentity& out) {
    auto lp = line.find('(');
    auto rp = line.find(')');
    auto eq = line.find('=');
    if (lp == std::string::npos || rp == std::string::npos || eq == std::string::npos || lp > rp || rp > eq) return false;

    auto strip_ws = [](const std::string& str) {
        std::string res;
        for (char ch : str) if (!std::isspace(static_cast<unsigned char>(ch))) res.push_back(ch);
        return res;
    };

    const std::string hdr = strip_ws(line.substr(lp + 1, rp - lp - 1));
    const auto c1 = hdr.find(',');
    if (c1 == std::string::npos) return false;
    const auto c2 = hdr.find(',', c1 + 1);
    if (c2 == std::string::npos || hdr.find(',', c2 + 1) != std::string::npos) return false;
    int k = 0, a = 0, b = 0;
    if (!parse_i32_strict(hdr.substr(0, c1), k) ||
        !parse_i32_strict(hdr.substr(c1 + 1, c2 - c1 - 1), a) ||
        !parse_i32_strict(hdr.substr(c2 + 1), b) ||
        k < 1 || a < 1 || b < 1) {
        return false;
    }

    auto parse_side = [&](const std::string& s, std::vector<std::pair<uint32_t, int32_t>>& vec) -> bool {
        vec.clear();
        std::stringstream ss(s);
        std::string tok;
        while (std::getline(ss, tok, '+')) {
            std::string clean = strip_ws(tok);
            if (clean.empty()) continue;
            auto star = clean.find('*');
            uint64_t base64 = 0;
            int32_t mult = 1;
            if (star == std::string::npos) {
                if (!parse_u64_strict(clean, base64)) return false;
            } else {
                if (!parse_u64_strict(clean.substr(0, star), base64) ||
                    !parse_i32_strict(clean.substr(star + 1), mult)) {
                    return false;
                }
            }
            if (base64 == 0 || base64 > UINT32_MAX || mult <= 0) return false;
            vec.push_back({static_cast<uint32_t>(base64), mult});
        }
        return !vec.empty();
    };

    std::string left_s = line.substr(rp + 1, eq - rp - 1);
    // strip trailing comment on rhs if any
    std::string right_raw = line.substr(eq + 1);
    auto cmt = right_raw.find('(');
    if (cmt != std::string::npos) right_raw = right_raw.substr(0, cmt);

    out.k = k;
    out.max_base = 0;
    if (!parse_side(left_s, out.lhs) || !parse_side(right_raw, out.rhs)) return false;
    for (auto& kv : out.lhs) out.max_base = std::max(out.max_base, kv.first);
    for (auto& kv : out.rhs) out.max_base = std::max(out.max_base, kv.first);
    return true;
}

// Weighted Schnorr-Euchner DeepLLL (delta = 0.99) under diagonal metric W[c] > 0.
// B undergoes ONLY exact integer unimodular row operations, preserving L_{k, bases} 100% exactly!
static void deeplll_reduce_weighted(std::vector<std::vector<int32_t>>& B,
                                    const std::vector<double>& W,
                                    double delta = 0.99) {
    const int d = static_cast<int>(B.size());
    const int M = static_cast<int>(B[0].size());
    std::vector<std::vector<double>> b_star(d, std::vector<double>(M, 0.0));
    std::vector<std::vector<double>> mu(d, std::vector<double>(d, 0.0));
    std::vector<double> B_norm(d, 0.0);

    auto recompute_gs = [&](int from_k) {
        for (int i = std::max(0, from_k); i < d; ++i) {
            for (int c = 0; c < M; ++c) b_star[i][c] = static_cast<double>(B[i][c]);
            for (int j = 0; j < i; ++j) {
                double dot = 0.0;
                for (int c = 0; c < M; ++c) dot += W[c] * static_cast<double>(B[i][c]) * b_star[j][c];
                mu[i][j] = (B_norm[j] > 1e-18) ? (dot / B_norm[j]) : 0.0;
                for (int c = 0; c < M; ++c) b_star[i][c] -= mu[i][j] * b_star[j][c];
            }
            double n2 = 0.0;
            for (int c = 0; c < M; ++c) n2 += W[c] * b_star[i][c] * b_star[i][c];
            B_norm[i] = n2;
        }
    };

    auto size_reduce_row = [&](int k) {
        for (int j = k - 1; j >= 0; --j) {
            if (std::abs(mu[k][j]) > 0.501) {
                double qd = std::round(mu[k][j]);
                if (std::abs(qd) > 1e7) return true; // bail out for full recompute
                int32_t q = static_cast<int32_t>(qd);
                if (q != 0) {
                    bool ovf = false;
                    for (int c = 0; c < M; ++c) {
                        int64_t nv = static_cast<int64_t>(B[k][c]) - static_cast<int64_t>(q) * B[j][c];
                        if (std::abs(nv) > 50000000LL) { ovf = true; break; }
                    }
                    if (ovf) return true;
                    for (int c = 0; c < M; ++c) B[k][c] -= q * B[j][c];
                    mu[k][j] -= qd;
                    for (int l = 0; l < j; ++l) mu[k][l] -= qd * mu[j][l];
                }
            }
        }
        return false; // incremental mu update is exact; b_star[k] is invariant!
    };

    recompute_gs(0);
    int k = 1;
    int iter = 0;
    const int max_iter = d * 28;
    while (k < d && iter++ < max_iter) {
        if (size_reduce_row(k)) recompute_gs(k);

        double C = 0.0;
        for (int c = 0; c < M; ++c) {
            double v = static_cast<double>(B[k][c]);
            C += W[c] * v * v;
        }
        int insert_pos = -1;
        for (int i = 0; i < k; ++i) {
            if (C < delta * B_norm[i]) {
                insert_pos = i;
                break;
            }
            C -= mu[k][i] * mu[k][i] * B_norm[i];
        }
        if (insert_pos != -1) {
            auto saved = std::move(B[k]);
            for (int j = k; j > insert_pos; --j) B[j] = std::move(B[j - 1]);
            B[insert_pos] = std::move(saved);
            recompute_gs(insert_pos);
            k = std::max(1, insert_pos);
        } else {
            ++k;
        }
    }
}

// Exact closed world-record reference table as of 2026-12-11 (euler.free.fr + Perrenet live DB)
static std::map<std::pair<int, int>, std::pair<int, bool>> build_ref_table() {
    // pair<closed_ref_n, is_derived_only>
    return {
        {{11,1},{15,false}}, {{11,2},{12,false}}, {{11,3},{11,false}}, {{11,4},{10,false}},
        {{11,5},{9,false}},  {{11,6},{8,false}},  {{11,7},{7,false}},  {{11,8},{8,false}},
        {{12,1},{19,false}}, {{12,2},{16,false}}, {{12,3},{15,false}}, {{12,4},{14,false}},
        {{12,5},{14,false}}, {{12,6},{11,false}}, {{12,7},{7,false}},  {{12,8},{8,false}},
        {{13,1},{21,false}}, {{13,2},{20,false}}, {{13,3},{18,false}}, {{13,4},{18,false}},
        {{13,5},{15,false}}, {{13,6},{12,false}}, {{13,7},{10,false}}, {{13,8},{9,false}}, {{13,9},{9,false}},
        {{14,1},{25,false}}, {{14,2},{21,false}}, {{14,3},{19,false}}, {{14,4},{18,false}},
        {{14,5},{17,false}}, {{14,6},{16,false}}, {{14,7},{13,false}}, {{14,8},{12,false}}, {{14,9},{9,false}},
        {{15,1},{28,false}}, {{15,2},{24,false}}, {{15,3},{23,false}}, {{15,4},{19,false}},
        {{15,5},{20,true}},  {{15,6},{16,false}}, {{15,7},{14,false}}, {{15,8},{14,false}},
        {{15,9},{13,false}}, {{15,10},{11,false}}, {{15,11},{11,false}},
        {{16,1},{49,false}}, {{16,2},{36,false}}, {{16,3},{35,false}}, {{16,4},{29,false}},
        {{16,5},{30,true}},  {{16,6},{31,false}}, {{16,7},{23,false}}, {{16,8},{22,false}},
        {{16,9},{22,false}}, {{16,10},{22,false}}, {{16,11},{12,false}}, {{16,12},{12,false}}
    };
}

static void usage(const char* prog) {
    std::cerr << "Usage: " << prog << " --basis <file> [--seeds f] [--pool f] [--out f] [--records f] "
                 "[--combine-only k] [--runs 800] [--starts 240] [--threads N] [--seed S]\n"
              << "  Requires: runs >= 1, starts >= 0, 0 <= threads <= 4096 (and k >= 2 for --combine-only).\n";
}

int main(int argc, char** argv) {
    std::string basis_file;
    std::string seeds_file;
    std::string pool_file;
    std::string out_file = "results/lattice_solutions.txt";
    std::string records_file = "results/world_records_new.txt";
    int combine_only_k = 0;
    bool has_combine_only = false;
    int num_sample_runs = 800;
    int num_starts = 240;
    uint64_t threads_in = std::max(1U, std::thread::hardware_concurrency());
    uint64_t seed = 20261211ULL;

    try {
        for (int i = 1; i < argc; ++i) {
            if (!std::strcmp(argv[i], "--basis") && i + 1 < argc) basis_file = argv[++i];
            else if (!std::strcmp(argv[i], "--seeds") && i + 1 < argc) seeds_file = argv[++i];
            else if (!std::strcmp(argv[i], "--pool") && i + 1 < argc) pool_file = argv[++i];
            else if (!std::strcmp(argv[i], "--out") && i + 1 < argc) out_file = argv[++i];
            else if (!std::strcmp(argv[i], "--records") && i + 1 < argc) records_file = argv[++i];
            else if (!std::strcmp(argv[i], "--combine-only") && i + 1 < argc) {
                has_combine_only = true;
                combine_only_k = require_i32_strict(argv[++i]);
            }
            else if (!std::strcmp(argv[i], "--runs") && i + 1 < argc) num_sample_runs = require_i32_strict(argv[++i]);
            else if (!std::strcmp(argv[i], "--starts") && i + 1 < argc) num_starts = require_i32_strict(argv[++i]);
            else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) threads_in = require_u64_strict(argv[++i]);
            else if (!std::strcmp(argv[i], "--seed") && i + 1 < argc) seed = require_u64_strict(argv[++i]);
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

    if (num_sample_runs < 1 || num_starts < 0 || threads_in > 4096 ||
        (has_combine_only && combine_only_k < 2)) {
        std::cerr << "Error: deeplll_descent requires runs >= 1, starts >= 0, 0 <= threads <= 4096"
                     " (and k >= 2 when --combine-only is specified).\n";
        usage(argv[0]);
        return 1;
    }
    const unsigned threads = (threads_in == 0) ? 1U : static_cast<unsigned>(threads_in);

    int k = 0, M = 0;
    std::vector<uint32_t> bases;
    std::vector<std::vector<int32_t>> init_B;

    if (has_combine_only) {
        // Pool-Combination-Only Mode across union of all bases in seeds_file + pool_file
        k = combine_only_k;
        std::set<uint32_t> bset;
        for (const auto& fn : {seeds_file, pool_file}) {
            if (fn.empty()) continue;
            std::ifstream ifs(fn);
            std::string line;
            while (std::getline(ifs, line)) {
                ParsedIdentity pi;
                if (parse_euler_line(line, pi) && pi.k == k && pi.max_base <= 350) {
                    for (auto& kv : pi.lhs) bset.insert(kv.first);
                    for (auto& kv : pi.rhs) bset.insert(kv.first);
                }
            }
        }
        if (bset.size() < 2) { std::cout << "[COMBINE-ONLY] No identities for k=" << k << "\n"; return 0; }
        bases.assign(bset.begin(), bset.end());
        M = static_cast<int>(bases.size());
    } else {
        if (basis_file.empty()) {
            usage(argv[0]);
            return 1;
        }
        std::ifstream ifs(basis_file);
        std::string tok_k, tok_M;
        if (!(ifs >> tok_k >> tok_M) ||
            !parse_i32_strict(tok_k, k) || !parse_i32_strict(tok_M, M) ||
            k < 2 || M < 2 || M > 10000) {
            std::cerr << "Error: invalid or unreadable basis header (requires k >= 2 and 2 <= M <= 10000).\n";
            return 1;
        }
        bases.resize(M);
        for (int i = 0; i < M; ++i) {
            std::string tok_b;
            uint64_t b64 = 0;
            if (!(ifs >> tok_b) || !parse_u64_strict(tok_b, b64) || b64 == 0 || b64 > UINT32_MAX) {
                std::cerr << "Error: invalid base entry in basis file.\n";
                return 1;
            }
            bases[i] = static_cast<uint32_t>(b64);
        }
        init_B.resize(M - 1, std::vector<int32_t>(M));
        for (int r = 0; r < M - 1; ++r) {
            for (int c = 0; c < M; ++c) {
                std::string tok_entry;
                if (!(ifs >> tok_entry) || !parse_i32_strict(tok_entry, init_B[r][c])) {
                    std::cerr << "Error: invalid or truncated basis matrix in basis file.\n";
                    return 1;
                }
            }
        }
    }

    std::unordered_map<uint32_t, int> base_to_idx;
    for (int i = 0; i < M; ++i) base_to_idx[bases[i]] = i;

    const auto ref_table = build_ref_table();

    // Load matching known & pooled identities embedded into Z^M
    std::vector<std::vector<int32_t>> external_identities;
    {
        std::set<std::vector<int32_t>> ext_dedup;
        for (const auto& fn : {seeds_file, pool_file}) {
            if (fn.empty()) continue;
            std::ifstream ifs(fn);
            std::string line;
            while (std::getline(ifs, line)) {
                ParsedIdentity pi;
                if (!parse_euler_line(line, pi) || pi.k != k) continue;
                bool fits = true;
                for (auto& kv : pi.lhs) if (!base_to_idx.count(kv.first)) { fits = false; break; }
                if (!fits) continue;
                for (auto& kv : pi.rhs) if (!base_to_idx.count(kv.first)) { fits = false; break; }
                if (!fits) continue;

                std::vector<int32_t> vec(M, 0);
                for (auto& kv : pi.lhs) vec[base_to_idx[kv.first]] += kv.second;
                for (auto& kv : pi.rhs) vec[base_to_idx[kv.first]] -= kv.second;
                if (normalize_relation32(vec) && ext_dedup.insert(vec).second) {
                    external_identities.push_back(std::move(vec));
                }
            }
        }
    }

    // Frontier & Tie-Pool state (focus strictly on world-record table m <= 16, tau = 16)
    constexpr int MAX_M = 16;
    constexpr size_t TAU = 16;
    std::atomic<int> frontier[MAX_M + 1];
    for (int m = 0; m <= MAX_M; ++m) frontier[m].store(999999, std::memory_order_relaxed);
    std::vector<std::set<std::vector<int32_t>>> tie_pools(MAX_M + 1);
    std::set<std::string> emitted_strings;
    std::mutex front_mtx;

    auto offer_candidate = [&](const int32_t* vec, bool save_to_pool_file) -> bool {
        int p = 0, q = 0;
        for (int c = 0; c < M; ++c) {
            if (vec[c] > 0) p += vec[c];
            else if (vec[c] < 0) q -= vec[c];
        }
        int m = std::min(p, q);
        int n = std::max(p, q);
        if (m < 1 || m > MAX_M) return false;
        int cur_best = frontier[m].load(std::memory_order_relaxed);
        if (n > cur_best) return false;

        // Canonicalize & verify in exact 256-bit arithmetic!
        std::vector<uint32_t> cl, cr;
        cl.reserve(p);
        cr.reserve(q);
        for (int c = 0; c < M; ++c) {
            if (vec[c] > 0) {
                for (int t = 0; t < vec[c]; ++t) cl.push_back(bases[c]);
            } else if (vec[c] < 0) {
                for (int t = 0; t < -vec[c]; ++t) cr.push_back(bases[c]);
            }
        }
        VerifiedSolution vsol;
        if (!canonicalize_and_verify(k, std::move(cl), std::move(cr), m, n, vsol)) return false;
        if (m < 1 || m > MAX_M) return false;

        // Reconstruct reduced canonical vector in Z^M
        std::vector<int32_t> cvec(M, 0);
        for (uint32_t b : vsol.lhs) cvec[base_to_idx[b]] += 1;
        for (uint32_t b : vsol.rhs) cvec[base_to_idx[b]] -= 1;
        if (!normalize_relation32(cvec)) return false;

        std::lock_guard<std::mutex> lk(front_mtx);
        int best_now = frontier[m].load(std::memory_order_relaxed);
        bool pool_changed = false;

        if (n < best_now) {
            frontier[m].store(n, std::memory_order_relaxed);
            tie_pools[m].clear();
            tie_pools[m].insert(cvec);
            pool_changed = true;
        } else if (n == best_now && tie_pools[m].size() < TAU) {
            pool_changed = tie_pools[m].insert(cvec).second;
        }

        if (pool_changed) {
            std::string es = vsol.to_euler_string();
            auto rit = ref_table.find({k, m});
            bool strict_record = (rit != ref_table.end() && n < rit->second.first);
            bool primitive_beats_derived = (rit != ref_table.end() && rit->second.second && n == rit->second.first);
            bool tied_record = (rit != ref_table.end() && !rit->second.second && n == rit->second.first);

            if (emitted_strings.insert(es).second) {
                if (strict_record || primitive_beats_derived) {
                    std::cout << "  *** WORLD RECORD IMPROVED *** " << es
                              << " [H=" << vsol.height() << ", old_ref=" << rit->second.first
                              << (rit->second.second ? " (derived)" : "") << "]" << std::endl;
                    std::ofstream rofs(records_file, std::ios::app);
                    rofs << es << "\n";
                    std::ofstream ofs(out_file, std::ios::app);
                    ofs << es << "\n";
                } else if (tied_record && n < best_now) {
                    std::cout << "  [TIED RECORD] " << es << " [H=" << vsol.height() << "]" << std::endl;
                }
                if (save_to_pool_file && !pool_file.empty() && m <= 24) {
                    int ref_lim = (rit != ref_table.end()) ? (rit->second.first + 6) : 36;
                    if (n <= ref_lim) {
                        std::ofstream pofs(pool_file, std::ios::app);
                        pofs << es << "\n";
                    }
                }
            }
        }
        return pool_changed;
    };

    const int weights[] = {0, 1, 2, 4, 8, 16, 1000};

    // Seed initial frontier with external identities (do not re-append them to pool_file)
    for (const auto& ev : external_identities) {
        offer_candidate(ev.data(), false);
    }

    if (combine_only_k == 0) {
        const int d = M - 1;
        std::cout << "[DEEPLLL-DESCENT] k=" << k << " M=" << M << " (max_base=" << bases.back()
                  << ", ext_seeds=" << external_identities.size()
                  << ") runs=" << num_sample_runs << " threads=" << threads << std::endl;

        // Step 1: Multi-threaded Ellipsoidal DeepLLL relation mining
        std::vector<std::set<std::vector<int16_t>>> thread_sets(threads);
        std::atomic<int> next_run{0};

        auto sieve_worker = [&](unsigned tid) {
            std::mt19937_64 rng(seed + tid * 999983ULL);
            auto& local_set = thread_sets[tid];

            if (tid == 0) {
                for (int r = 0; r < d; ++r) {
                    std::vector<int16_t> v(M);
                    bool ok = true;
                    for (int c = 0; c < M; ++c) {
                        if (std::abs(init_B[r][c]) > 30000) { ok = false; break; }
                        v[c] = static_cast<int16_t>(init_B[r][c]);
                    }
                    if (ok && normalize_relation(v)) local_set.insert(std::move(v));
                }
                for (const auto& ev : external_identities) {
                    std::vector<int16_t> v(M);
                    bool ok = true;
                    int l1 = 0;
                    for (int c = 0; c < M; ++c) {
                        if (std::abs(ev[c]) > 10000) { ok = false; break; }
                        v[c] = static_cast<int16_t>(ev[c]);
                        l1 += std::abs(ev[c]);
                    }
                    if (ok && l1 <= 160 && normalize_relation(v)) local_set.insert(std::move(v));
                }
            }

            std::uniform_real_distribution<double> logw_dist(-1.15, 1.15);
            std::uniform_int_distribution<int> col_dist(0, M - 1);
            std::uniform_int_distribution<int> row_dist(0, d - 1);
            std::uniform_int_distribution<int> sgn_dist(0, 1);

            while (true) {
                int r_id = next_run.fetch_add(1, std::memory_order_relaxed);
                if (r_id >= num_sample_runs) break;

                auto B = init_B;
                std::shuffle(B.begin(), B.end(), rng);
                for (int s = 0; s < d; ++s) {
                    int i = row_dist(rng), j = row_dist(rng);
                    if (i == j) continue;
                    int sgn = sgn_dist(rng) ? 1 : -1;
                    bool ovf = false;
                    for (int c = 0; c < M; ++c) {
                        if (std::abs(B[i][c] + sgn * B[j][c]) > 500) { ovf = true; break; }
                    }
                    if (!ovf) {
                        for (int c = 0; c < M; ++c) B[i][c] += sgn * B[j][c];
                    }
                }

                // Random ellipsoidal coordinate metric W[c]: forces DeepLLL into distinct basins & cosets!
                std::vector<double> W(M, 1.0);
                if (r_id > 0) {
                    for (int c = 0; c < M; ++c) W[c] = std::exp(logw_dist(rng));
                    if (r_id % 3 == 1) {
                        // Anchor 2..5 random bases with small penalty so unbalanced relations emerge
                        int n_anc = 2 + (r_id % 4);
                        for (int a = 0; a < n_anc; ++a) W[col_dist(rng)] = 0.12;
                    }
                }

                deeplll_reduce_weighted(B, W, 0.99);

                for (int r = 0; r < d; ++r) {
                    std::vector<int16_t> v(M);
                    bool ok = true;
                    int l1 = 0;
                    for (int c = 0; c < M; ++c) {
                        if (std::abs(B[r][c]) > 10000) { ok = false; break; }
                        v[c] = static_cast<int16_t>(B[r][c]);
                        l1 += std::abs(B[r][c]);
                    }
                    if (ok && l1 <= 130 && normalize_relation(v)) {
                        local_set.insert(std::move(v));
                    }
                }
            }
        };

        {
            std::vector<std::thread> pool;
            for (unsigned t = 0; t < threads; ++t) pool.emplace_back(sieve_worker, t);
            for (auto& th : pool) th.join();
        }

        std::set<std::vector<int16_t>> merged_set;
        for (auto& s : thread_sets) {
            for (auto& v : s) merged_set.insert(v);
            s.clear();
        }
        std::vector<std::vector<int16_t>> move_db(merged_set.begin(), merged_set.end());
        merged_set.clear();
        std::cout << "  Collected |D| = " << move_db.size() << " unique short relation moves." << std::endl;
        if (move_db.empty()) return 0;

        // Step 2: Build rich starts = Known-Identity starts + Coset starts + Basis starts + Random pairs
        std::vector<std::vector<int32_t>> starts;
        {
            std::mt19937_64 srng(seed + 777);
            std::uniform_int_distribution<size_t> d_dist(0, move_db.size() - 1);

            // (a) Known-identity & pooled starts + 6 random perturbations each (Childers Sec. 5.4)
            for (const auto& ev : external_identities) {
                starts.push_back(ev);
                for (int p = 0; p < 6; ++p) {
                    const auto& u = move_db[d_dist(srng)];
                    int sgn = (p & 1) ? 1 : -1;
                    std::vector<int32_t> st(M);
                    int nz = 0;
                    for (int c = 0; c < M; ++c) {
                        st[c] = ev[c] + sgn * static_cast<int32_t>(u[c]);
                        if (st[c] != 0) ++nz;
                    }
                    if (nz > 0) starts.push_back(std::move(st));
                }
            }

            // (b) Coset starts from basis rows with nonzero 0th or 1st moment (Childers Sec. 6.2)
            for (int r = 0; r < d; ++r) {
                int64_t m0 = 0, m1 = 0;
                for (int c = 0; c < M; ++c) {
                    m0 += init_B[r][c];
                    m1 += static_cast<int64_t>(init_B[r][c]) * bases[c];
                }
                starts.push_back(init_B[r]);
                offer_candidate(init_B[r].data(), true);
                if (m0 != 0 || m1 != 0) {
                    for (int mult : {2, 3}) {
                        const auto& u = move_db[d_dist(srng)];
                        std::vector<int32_t> st(M);
                        for (int c = 0; c < M; ++c) st[c] = mult * init_B[r][c] + u[c];
                        starts.push_back(std::move(st));
                    }
                }
            }

            // (c) Fill up to at least num_starts with random singletons & pairs from move_db
            for (int extra = 0; extra < num_starts; ++extra) {
                size_t i = d_dist(srng), j = d_dist(srng);
                std::vector<int32_t> st(M);
                if (extra % 3 == 0) {
                    for (int c = 0; c < M; ++c) st[c] = move_db[i][c];
                } else {
                    int sgn = (extra & 1) ? 1 : -1;
                    for (int c = 0; c < M; ++c) st[c] = static_cast<int32_t>(move_db[i][c]) + sgn * move_db[j][c];
                }
                offer_candidate(st.data(), true);
                starts.push_back(std::move(st));
            }
        }

        // Precompute sparse representations of move_db for ~10x faster dual-sign inner loop!
        struct SparseEntry { uint16_t idx; int16_t delta; };
        std::vector<std::vector<SparseEntry>> sparse_db(move_db.size());
        for (size_t i = 0; i < move_db.size(); ++i) {
            for (int c = 0; c < M; ++c) {
                if (move_db[i][c] != 0) {
                    sparse_db[i].push_back({static_cast<uint16_t>(c), move_db[i][c]});
                }
            }
        }

        // Run parallel multi-weight greedy descent (Algorithm 1)
        const int total_tasks = static_cast<int>(starts.size()) * 7;
        std::atomic<int> next_task{0};

        auto descent_worker = [&]() {
            std::vector<int32_t> cur(M), cand(M);
            while (true) {
                int tid = next_task.fetch_add(1, std::memory_order_relaxed);
                if (tid >= total_tasks) break;
                int s_idx = tid / 7;
                int w = weights[tid % 7];
                cur = starts[s_idx];

                int64_t cur_p = 0, cur_q = 0;
                for (int c = 0; c < M; ++c) {
                    if (cur[c] > 0) cur_p += cur[c];
                    else if (cur[c] < 0) cur_q -= cur[c];
                }
                if (cur_p == 0 && cur_q == 0) continue;
                int64_t cur_f = static_cast<int64_t>(w) * std::min(cur_p, cur_q) + cur_p + cur_q;

                for (int step = 0; step < 250; ++step) {
                    int64_t best_f = cur_f;
                    size_t best_u = 0;
                    int best_sgn = 0;
                    int64_t best_p = 0, best_q = 0;

                    for (size_t u_idx = 0; u_idx < sparse_db.size(); ++u_idx) {
                        const auto& sp = sparse_db[u_idx];
                        int64_t pp = cur_p, qp = cur_q;
                        int64_t pm = cur_p, qm = cur_q;
                        for (const auto& e : sp) {
                            int32_t ov = cur[e.idx];
                            int32_t opos = ov > 0 ? ov : 0;
                            int32_t oneg = ov < 0 ? -ov : 0;
                            int32_t vp = ov + e.delta;
                            pp += (vp > 0 ? vp : 0) - opos;
                            qp += (vp < 0 ? -vp : 0) - oneg;
                            int32_t vm = ov - e.delta;
                            pm += (vm > 0 ? vm : 0) - opos;
                            qm += (vm < 0 ? -vm : 0) - oneg;
                        }
                        if (pp + qp > 0) {
                            int mp = static_cast<int>(std::min(pp, qp));
                            int np = static_cast<int>(std::max(pp, qp));
                            if (mp >= 1 && mp <= MAX_M && np <= frontier[mp].load(std::memory_order_relaxed)) {
                                cand = cur;
                                for (const auto& e : sp) cand[e.idx] += e.delta;
                                offer_candidate(cand.data(), true);
                            }
                            int64_t fp = static_cast<int64_t>(w) * mp + pp + qp;
                            if (fp < best_f) {
                                best_f = fp; best_u = u_idx; best_sgn = 1; best_p = pp; best_q = qp;
                            }
                        }
                        if (pm + qm > 0) {
                            int mm = static_cast<int>(std::min(pm, qm));
                            int nm = static_cast<int>(std::max(pm, qm));
                            if (mm >= 1 && mm <= MAX_M && nm <= frontier[mm].load(std::memory_order_relaxed)) {
                                cand = cur;
                                for (const auto& e : sp) cand[e.idx] -= e.delta;
                                offer_candidate(cand.data(), true);
                            }
                            int64_t fm = static_cast<int64_t>(w) * mm + pm + qm;
                            if (fm < best_f) {
                                best_f = fm; best_u = u_idx; best_sgn = -1; best_p = pm; best_q = qm;
                            }
                        }
                    }
                    if (best_sgn == 0) break;
                    for (const auto& e : sparse_db[best_u]) cur[e.idx] += best_sgn * e.delta;
                    cur_p = best_p;
                    cur_q = best_q;
                    cur_f = best_f;
                }
            }
        };

        {
            std::vector<std::thread> pool;
            for (unsigned t = 0; t < threads; ++t) pool.emplace_back(descent_worker);
            for (auto& th : pool) th.join();
        }
    }

    // Step 3: Childers (2026) Algorithm 2 — Multi-Ordering Pool Combination!
    const int max_rounds = (combine_only_k > 0) ? 8 : 1;
    const int max_ords   = (combine_only_k > 0) ? 4 : 1;
    for (int round = 0; round < max_rounds; ++round) {
        std::set<std::vector<int32_t>> pset(external_identities.begin(), external_identities.end());
        {
            std::lock_guard<std::mutex> lk(front_mtx);
            for (int m = 1; m <= MAX_M; ++m) {
                for (const auto& tv : tie_pools[m]) pset.insert(tv);
            }
        }
        if (pset.size() < 2) break;
        std::vector<std::vector<int32_t>> P_base(pset.begin(), pset.end());
        std::atomic<bool> any_changed{false};

        for (int ord = 0; ord < max_ords; ++ord) {
            auto Q = P_base;
            if (ord > 0) {
                std::mt19937_64 orng(seed + round * 131ULL + ord);
                std::shuffle(Q.begin(), Q.end(), orng);
            }
            const int c_tasks = static_cast<int>(Q.size()) * 7;
            std::atomic<int> next_ct{0};

            auto combine_worker = [&]() {
                std::vector<int32_t> cur(M), cand(M);
                while (true) {
                    int tid = next_ct.fetch_add(1, std::memory_order_relaxed);
                    if (tid >= c_tasks) break;
                    cur = Q[tid / 7];
                    int w = weights[tid % 7];

                    int64_t cp = 0, cq = 0;
                    for (int c = 0; c < M; ++c) {
                        if (cur[c] > 0) cp += cur[c];
                        else if (cur[c] < 0) cq -= cur[c];
                    }
                    int64_t cur_f = static_cast<int64_t>(w) * std::min(cp, cq) + cp + cq;

                    for (int step = 0; step < 120; ++step) {
                        int64_t best_f = cur_f;
                        size_t best_u = 0;
                        int best_sgn = 0;
                        for (size_t u_idx = 0; u_idx < Q.size(); ++u_idx) {
                            const int32_t* u = Q[u_idx].data();
                            for (int sgn : {1, -1}) {
                                int64_t p = 0, q = 0;
                                for (int c = 0; c < M; ++c) {
                                    int32_t val = cur[c] + sgn * u[c];
                                    p += (val > 0) ? val : 0;
                                    q += (val < 0) ? -val : 0;
                                }
                                if (p + q == 0) continue;
                                int m = static_cast<int>(std::min(p, q));
                                int n = static_cast<int>(std::max(p, q));
                                if (m >= 1 && m <= MAX_M && n <= frontier[m].load(std::memory_order_relaxed)) {
                                    for (int c = 0; c < M; ++c) cand[c] = cur[c] + sgn * u[c];
                                    if (offer_candidate(cand.data(), true)) {
                                        any_changed.store(true, std::memory_order_relaxed);
                                    }
                                }
                                int64_t f_val = static_cast<int64_t>(w) * m + p + q;
                                if (f_val < best_f) {
                                    best_f = f_val;
                                    best_u = u_idx;
                                    best_sgn = sgn;
                                }
                            }
                        }
                        if (best_sgn == 0) break;
                        const int32_t* bu = Q[best_u].data();
                        for (int c = 0; c < M; ++c) cur[c] += best_sgn * bu[c];
                        cur_f = best_f;
                    }
                }
            };

            std::vector<std::thread> pool;
            for (unsigned t = 0; t < threads; ++t) pool.emplace_back(combine_worker);
            for (auto& th : pool) th.join();
        }
        if (!any_changed.load(std::memory_order_relaxed)) break;
    }

    std::cout << "[FRONTIER SUMMARY k=" << k << "] ";
    for (int m = 1; m <= 16; ++m) {
        int fv = frontier[m].load();
        if (fv < 999999) std::cout << "(" << m << ":" << fv << ") ";
    }
    std::cout << std::endl;
    return 0;
}
