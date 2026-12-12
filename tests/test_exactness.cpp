#include "mitm_engine.hpp"
#include <array>
#include <cassert>
#include <iostream>
#include <string>
#include <unordered_map>

using namespace eslp;

// Verbatim copy of the portable bit-by-bit mod_u64 fallback in include/u256.hpp
// (exercised on GPU device and non-int128 targets) for direct cross-checking on host.
static constexpr uint64_t mod_u64_bit_fallback(const u256& v, uint64_t mod) {
    uint64_t rem = 0;
    for (int i = 3; i >= 0; --i) {
        for (int b = 63; b >= 0; --b) {
            uint64_t bit = (v.w[i] >> b) & 1ULL;
            if (rem >= mod - rem) {
                rem = rem - (mod - rem) + bit;
                if (rem >= mod) rem -= mod;
            } else {
                rem = (rem << 1) | bit;
                if (rem >= mod) rem -= mod;
            }
        }
    }
    return rem;
}

// Pure naive reference enumerator (no Fermat signatures, no signed shifting, no slicing)
// for ground-truth cross-validation at small H, using an exact 262,144-bit presence bitmap
// in front of lhs_map.find (zero false negatives).
static std::vector<VerifiedSolution> naive_reference_search(int k, int m, int n, uint32_t H) {
    std::vector<u256> p256(H + 1);
    for (uint32_t x = 0; x <= H; ++x) p256[x] = u256::pow_u64(x, k);

    std::array<uint64_t, 4096> bloom{};
    auto mix_bloom = [](uint64_t z) -> uint32_t {
        z ^= z >> 30;
        z *= 0xbf58476d1ce4e5b9ULL;
        z ^= z >> 27;
        return static_cast<uint32_t>(z) & 262143U;
    };

    std::unordered_map<uint64_t, std::vector<std::vector<uint32_t>>> lhs_map;
    std::vector<uint32_t> cur;

    auto gen_lhs = [&](auto& self, int idx, uint32_t max_v, uint64_t fp) -> void {
        if (idx == m) {
            uint32_t bit = mix_bloom(fp);
            bloom[bit >> 6] |= (1ULL << (bit & 63U));
            lhs_map[fp].push_back(cur);
            return;
        }
        for (uint32_t x = max_v; x >= 1; --x) {
            cur.push_back(x);
            self(self, idx + 1, x, fp + p256[x].w[0]);
            cur.pop_back();
            if (x == 1) break;
        }
    };
    gen_lhs(gen_lhs, 0, H, 0ULL);

    std::vector<VerifiedSolution> out;
    std::vector<uint32_t> rcur;
    auto gen_rhs = [&](auto& self, int idx, uint32_t max_v, uint64_t fp) -> void {
        if (idx == n) {
            uint32_t bit = mix_bloom(fp);
            if ((bloom[bit >> 6] & (1ULL << (bit & 63U))) == 0ULL) return;
            auto it = lhs_map.find(fp);
            if (it != lhs_map.end()) {
                for (const auto& lvec : it->second) {
                    VerifiedSolution vs;
                    if (canonicalize_and_verify(k, lvec, rcur, m, n, vs)) {
                        bool dup = false;
                        for (const auto& e : out) if (e == vs) { dup = true; break; }
                        if (!dup) out.push_back(vs);
                    }
                }
            }
            return;
        }
        for (uint32_t x = max_v; x >= 1; --x) {
            rcur.push_back(x);
            self(self, idx + 1, x, fp + p256[x].w[0]);
            rcur.pop_back();
            if (x == 1) break;
        }
    };
    gen_rhs(gen_rhs, 0, H, 0ULL);

    std::sort(out.begin(), out.end(), [](const VerifiedSolution& a, const VerifiedSolution& b) {
        if (a.height() != b.height()) return a.height() < b.height();
        return a.lhs < b.lhs;
    });
    return out;
}

int main(int argc, char** argv) {
    std::cout << "=== 1. Testing u256 arithmetic, limb boundaries & mod_u64 ===\n";
    {
        // Zero and limb carry/borrow boundary checks
        u256 z(0);
        assert(z.is_zero());
        assert(z.to_dec() == "0");

        u256 c_in(UINT64_MAX, UINT64_MAX, UINT64_MAX, 0ULL);
        u256 c_out = c_in + u256(1ULL);
        assert(c_out == u256(0ULL, 0ULL, 0ULL, 1ULL));
        assert((c_out - u256(1ULL)) == c_in);

        u256 c_alt = u256(UINT64_MAX, 0ULL, UINT64_MAX, 0ULL) + u256(1ULL, UINT64_MAX, 0ULL, 0ULL);
        assert(c_alt == u256(0ULL, 0ULL, 0ULL, 1ULL));

        // mul_u64 boundary: (2^128 - 1) * (2^64 - 1) = 2^192 - 2^128 - 2^64 + 1
        u256 prod = u256(UINT64_MAX, UINT64_MAX, 0ULL, 0ULL).mul_u64(UINT64_MAX);
        assert(prod == u256(1ULL, UINT64_MAX, UINT64_MAX - 1ULL, 0ULL));

        // Maximum 256-bit value 2^256 - 1 decimal conversion
        u256 max256(UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX);
        assert(max256.to_dec() ==
               "115792089237316195423570985008687907853269984665640564039457584007913129639935");

        // Verify Pearson (6,1,6) in u256
        u256 lhs = u256::pow_u64(32673727ULL, 6);
        u256 rhs(0);
        for (uint64_t b : {10874440ULL, 14329791ULL, 16860816ULL, 17333484ULL, 21743400ULL, 31884216ULL}) {
            rhs += u256::pow_u64(b, 6);
        }
        assert(lhs == rhs);
        assert(lhs.to_dec() == "1216723948609537623762005588355347503242645889");

        // Verify 12th power > 2^128: (5000)^12 = 244140625000000000000000000000000000000000000
        u256 big12 = u256::pow_u64(5000ULL, 12);
        assert(big12.to_dec() == "244140625000000000000000000000000000000000000");
        assert(big12.mod_u64(97) == 22);

        // Cross-check host __int128 mod_u64 against portable bit-by-bit device fallback
        // including >= 2^63 moduli that exercise the `rem >= mod - rem` branch.
        const u256 test_vals[] = {z, u256(1ULL), lhs, big12, max256};
        const uint64_t test_mods[] = {
            2ULL, 3ULL, 97ULL, 65537ULL,
            (1ULL << 63) + 29ULL, UINT64_MAX - 58ULL, UINT64_MAX
        };
        for (const auto& v : test_vals) {
            for (uint64_t m : test_mods) {
                assert(v.mod_u64(m) == mod_u64_bit_fallback(v, m));
            }
        }

        // Exact non-overflow capacity predicate u256::fits_power_sum & exception guards
        static_assert(u256::fits_power_sum(2ULL, 255, 1ULL) == true);
        static_assert(u256::fits_power_sum(2ULL, 255, 2ULL) == false);
        static_assert(u256::fits_power_sum(2ULL, 256, 1ULL) == false);
        static_assert(u256::fits_power_sum(50000ULL, 60, 4ULL) == false);
        static_assert(u256::fits_power_sum(65535ULL, 15, 16ULL) == true);
        static_assert(u256::fits_power_sum(65535ULL, 16, 1ULL) == true);
        static_assert(u256::fits_power_sum(65535ULL, 16, 2ULL) == false);
        static_assert(u256::fits_power_sum(65535ULL, 16, 16ULL) == false);
        assert(!u256::fits_power_sum(2ULL, -1, 1ULL));
        assert(u256::fits_power_sum(0ULL, 500, 100ULL));
        assert(u256::fits_power_sum(50000ULL, 60, 0ULL));

        u256 chk_res;
        assert(u256::mul_u64_checked(max256, 1ULL, chk_res) && chk_res == max256);
        assert(!u256::mul_u64_checked(max256, 2ULL, chk_res));

        // Verify canonicalize_and_verify rejects 256-bit wrap-around candidates
        VerifiedSolution dummy_ovf;
        assert(!canonicalize_and_verify(60, {50000, 49999}, {49998, 49997}, 2, 2, dummy_ovf));

        // Verify CpuMitmEngine out-of-range constructor and run_exhaustive guards
        auto expect_invalid = [](auto fn) {
            bool caught = false;
            try { fn(); } catch (const std::invalid_argument&) { caught = true; }
            assert(caught);
        };
        expect_invalid([]() { CpuMitmEngine bad_h(4, 70000); });
        expect_invalid([]() { CpuMitmEngine bad_k(60, 50000); });
        expect_invalid([]() {
            CpuMitmEngine eng(4, 10, 1000, 1);
            eng.run_exhaustive({{9, 9}}, false); // T = 18 > 16
        });
        expect_invalid([]() {
            CpuMitmEngine eng(16, 65535, 1000, 1); // 65535^16 < 2^256, but 16 * 65535^16 >= 2^256
            eng.run_exhaustive({{8, 8}}, false);
        });

        std::cout << "[PASS] u256 limb carry/borrow, mul_u64, fits_power_sum, guards, and device mod_u64 fallback.\n";
    }

    std::cout << "\n=== 2. Brute-force bit-exact cross-checks (including forced slice overflow!) ===\n";
    struct Case { int k, m, n; uint32_t H; size_t tiny_cap; bool require_retry; };
    const Case cases[] = {
        {4, 2, 2, 165,    12, true},   // Euler (4,2,2) min H=158; forces overflow retries
        {5, 1, 4, 150,    65, true},   // Lander-Parkin (5,1,4) H=144 (d=1); forces overflow retries
        {6, 3, 3,  30,     8, true},   // Subba-Rao (6,3,3) H=23; forces Phase-A->B + Phase-B retries
        {6, 3, 4,  95,    70, true},   // (6,3,4) 4 primitive sols; forces overflow retries
        {7, 3, 5,  25,    20, true},   // (7,3,5) d=1 forced overflow retries
        {7, 3, 5, 100, 50000, false},  // (7,3,5) H<=100 min H=96 exact match vs naive
        {7, 2, 6,  35,    35, true},   // (7,2,6) d=2 forced overflow retries
    };

    uint64_t total_retries = 0;
    for (const auto& c : cases) {
        auto ref = naive_reference_search(c.k, c.m, c.n, c.H);
        CpuMitmEngine eng_sliced(c.k, c.H, c.tiny_cap, 4);
        auto res_sliced = eng_sliced.run_exhaustive({{c.m, c.n}}, false);

        CpuMitmEngine eng_full(c.k, c.H, 10'000'000, 4);
        auto res_full = eng_full.run_exhaustive({{c.m, c.n}}, false);

        if (c.require_retry) {
            assert(res_sliced.slice_overflow_retries > 0);
        }
        total_retries += res_sliced.slice_overflow_retries;

        assert(res_sliced.solutions.size() == ref.size());
        assert(res_full.solutions.size() == ref.size());
        for (size_t i = 0; i < ref.size(); ++i) {
            assert(res_sliced.solutions[i] == ref[i]);
            assert(res_full.solutions[i] == ref[i]);
        }
        std::cout << "[PASS] (" << c.k << "," << c.m << "," << c.n << ") H<=" << c.H
                  << ": matched naive reference (" << ref.size() << " primitive sols, "
                  << "overflow retries=" << res_sliced.slice_overflow_retries << ")\n";
    }
    assert(total_retries >= 20);
    std::cout << "[PASS] Total forced overflow re-slicings verified: " << total_retries << "\n";

    std::cout << "\n=== 3. Historical target reproduction & k=12 schedule exactness ===\n";
    {
        // Reproduce Randy Ekl's minimal (7, 4, 4) H=149 (149^7+123^7+14^7+10^7 = 146^7+129^7+90^7+15^7)
        CpuMitmEngine eng7(7, 155, 5'000'000, 0);
        auto r7 = eng7.run_exhaustive({{4, 4}}, true);
        assert(r7.solutions.size() == 1);
        assert(r7.solutions[0].height() == 149);
        std::cout << "[PASS] Reproduced unique minimal (7,4,4) H=149!\n";
    }
    {
        // Verify exact Fermat schedule counts for (12,7,7) at H=150 (Table 2: 13 non-empty buckets,
        // 2,171 active conservation classes, 48,525 Side-2 bucket multisets) + Childers H=99 identity.
        BasePartition p12(12, 150);
        size_t non_empty = 0;
        for (const auto& b : p12.buckets) if (!b.empty()) ++non_empty;
        auto s12 = build_mitm_schedule(p12, {{7, 7}});
        assert(p12.num_types == 16 && non_empty == 13);
        assert(s12.classes.size() == 2171 && s12.total_r2_multisets == 48525);

        VerifiedSolution ch12;
        bool ok12 = canonicalize_and_verify(
            12,
            {99, 77, 74, 73, 73, 54, 30},
            {95, 89, 88, 48, 42, 37, 3},
            7, 7, ch12);
        assert(ok12 && ch12.height() == 99);
        std::cout << "[PASS] Verified (12,7,7) H=150 schedule (13 non-empty buckets, 2,171 classes, "
                     "48,525 R2 multisets) & Childers H=99!\n";

        if (argc > 1 && std::string(argv[1]) == "--full-k12") {
            CpuMitmEngine eng12(12, 100, 5'000'000, 0);
            auto r12 = eng12.run_exhaustive({{7, 7}}, true);
            assert(r12.solutions.size() == 1 && r12.solutions[0].height() == 99);
            std::cout << "[PASS] Optional full CPU (12,7,7) H<=100 scan reproduced unique H=99!\n";
        }
    }

    // 7. Strict CLI numeric parser & total mod_u64 boundary tests
    {
        u256 sample = u256::pow_u64(99, 12);
        assert(sample.mod_u64(0) == 0);
        assert(sample.mod_u64(1) == 0);

        uint64_t u = 0;
        assert(parse_u64_strict("0", u) && u == 0ULL);
        assert(parse_u64_strict("18446744073709551615", u) && u == UINT64_MAX);
        for (const char* bad_u : {"", "-5", "-2", "-18446744073709551606", "+10",
                                  "10abc", "2e3", " 10", "10 ", "18446744073709551616"}) {
            assert(!parse_u64_strict(bad_u, u));
        }

        int iv = 0;
        assert(parse_i32_strict("0", iv) && iv == 0);
        assert(parse_i32_strict("-2147483648", iv) && iv == INT32_MIN);
        assert(parse_i32_strict("2147483647", iv) && iv == INT32_MAX);
        for (const char* bad_i : {"", "-", "+5", "10abc", "2e3", " 8", "8 ",
                                  "2147483648", "-2147483649"}) {
            assert(!parse_i32_strict(bad_i, iv));
        }
        std::cout << "[PASS] Verified strict CLI numeric parsers & total u256::mod_u64!\n";
    }

    std::cout << "\nALL EXACTNESS & HISTORICAL REPRODUCTION TESTS PASSED!\n";
    return 0;
}
