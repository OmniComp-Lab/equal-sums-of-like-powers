#pragma once
#include <cstdint>
#include <string>
#include <algorithm>

#ifdef __CUDACC__
#define ESLP_HD __host__ __device__
#else
#define ESLP_HD
#endif

namespace eslp {

// Fixed-width unsigned 256-bit integer (little-endian 64-bit limbs).
// Zero heap allocation; works identically on Apple Silicon clang++ and NVIDIA nvcc.
struct u256 {
    uint64_t w[4];

    ESLP_HD constexpr u256() : w{0, 0, 0, 0} {}
    ESLP_HD constexpr explicit u256(uint64_t v) : w{v, 0, 0, 0} {}
    ESLP_HD constexpr u256(uint64_t w0, uint64_t w1, uint64_t w2, uint64_t w3)
        : w{w0, w1, w2, w3} {}

    ESLP_HD constexpr bool is_zero() const {
        return (w[0] | w[1] | w[2] | w[3]) == 0;
    }

    ESLP_HD constexpr bool operator==(const u256& o) const {
        return w[0] == o.w[0] && w[1] == o.w[1] && w[2] == o.w[2] && w[3] == o.w[3];
    }
    ESLP_HD constexpr bool operator!=(const u256& o) const { return !(*this == o); }

    ESLP_HD constexpr bool operator<(const u256& o) const {
        for (int i = 3; i >= 0; --i) {
            if (w[i] != o.w[i]) return w[i] < o.w[i];
        }
        return false;
    }
    ESLP_HD constexpr bool operator<=(const u256& o) const { return !(o < *this); }
    ESLP_HD constexpr bool operator>(const u256& o) const { return o < *this; }
    ESLP_HD constexpr bool operator>=(const u256& o) const { return !(*this < o); }

    ESLP_HD static constexpr void mul64(uint64_t a, uint64_t b, uint64_t& lo, uint64_t& hi) {
#if defined(__CUDA_ARCH__)
        lo = a * b;
        hi = __umul64hi(a, b);
#elif defined(__SIZEOF_INT128__)
        unsigned __int128 p = static_cast<unsigned __int128>(a) * b;
        lo = static_cast<uint64_t>(p);
        hi = static_cast<uint64_t>(p >> 64);
#else
        uint64_t a_lo = a & 0xFFFFFFFFULL, a_hi = a >> 32;
        uint64_t b_lo = b & 0xFFFFFFFFULL, b_hi = b >> 32;
        uint64_t p0 = a_lo * b_lo;
        uint64_t p1 = a_lo * b_hi;
        uint64_t p2 = a_hi * b_lo;
        uint64_t p3 = a_hi * b_hi;
        uint64_t mid = (p0 >> 32) + (p1 & 0xFFFFFFFFULL) + (p2 & 0xFFFFFFFFULL);
        lo = (p0 & 0xFFFFFFFFULL) | (mid << 32);
        hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
#endif
    }

    ESLP_HD constexpr u256 operator+(const u256& o) const {
        u256 res;
        uint64_t carry = 0;
        for (int i = 0; i < 4; ++i) {
            uint64_t s1 = w[i] + o.w[i];
            uint64_t c1 = (s1 < w[i]) ? 1ULL : 0ULL;
            uint64_t s2 = s1 + carry;
            uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
            res.w[i] = s2;
            carry = c1 + c2;
        }
        return res;
    }

    ESLP_HD constexpr u256& operator+=(const u256& o) {
        *this = *this + o;
        return *this;
    }

    // Assumes *this >= o (caller checks magnitude before subtraction).
    ESLP_HD constexpr u256 operator-(const u256& o) const {
        u256 res;
        uint64_t borrow = 0;
        for (int i = 0; i < 4; ++i) {
            uint64_t d1 = w[i] - o.w[i];
            uint64_t b1 = (w[i] < o.w[i]) ? 1ULL : 0ULL;
            uint64_t b2 = (d1 < borrow) ? 1ULL : 0ULL;
            res.w[i] = d1 - borrow;
            borrow = b1 + b2;
        }
        return res;
    }

    ESLP_HD constexpr u256& operator-=(const u256& o) {
        *this = *this - o;
        return *this;
    }

    ESLP_HD constexpr u256 mul_u64(uint64_t m) const {
        u256 res;
        uint64_t carry = 0;
        for (int i = 0; i < 4; ++i) {
            uint64_t lo = 0, hi = 0;
            mul64(w[i], m, lo, hi);
            uint64_t s = lo + carry;
            uint64_t c = (s < lo) ? 1ULL : 0ULL;
            res.w[i] = s;
            carry = hi + c;
        }
        return res;
    }

    // Exact overflow-checked multiplication by 64-bit scalar: returns true iff a * m < 2^256.
    ESLP_HD static constexpr bool mul_u64_checked(const u256& a, uint64_t m, u256& res) {
        res = u256();
        if (m == 0) return true;
        uint64_t carry = 0;
        for (int i = 0; i < 4; ++i) {
            uint64_t lo = 0, hi = 0;
            mul64(a.w[i], m, lo, hi);
            uint64_t s = lo + carry;
            uint64_t c = (s < lo) ? 1ULL : 0ULL;
            res.w[i] = s;
            carry = hi + c;
        }
        return carry == 0;
    }

    // Exact non-overflow predicate: returns true iff k >= 0 and terms * (base^k) < 2^256.
    ESLP_HD static constexpr bool fits_power_sum(uint64_t base, int k, uint64_t terms) {
        if (k < 0) return false;
        if (terms == 0 || k == 0 || base == 0) return true;
        if (base >= 2 && k >= 256) return false;
        u256 acc(1ULL);
        for (int i = 0; i < k; ++i) {
            u256 nxt;
            if (!mul_u64_checked(acc, base, nxt)) return false;
            acc = nxt;
        }
        u256 total;
        return mul_u64_checked(acc, terms, total);
    }

    ESLP_HD constexpr uint64_t mod_u64(uint64_t mod) const {
        if (mod <= 1) return 0;
#if defined(__SIZEOF_INT128__) && !defined(__CUDA_ARCH__)
        unsigned __int128 rem = 0;
        for (int i = 3; i >= 0; --i) {
            rem = ((rem << 64) | w[i]) % mod;
        }
        return static_cast<uint64_t>(rem);
#else
        // Portable bit-by-bit fallback on device or non-int128 platforms
        uint64_t rem = 0;
        for (int i = 3; i >= 0; --i) {
            for (int b = 63; b >= 0; --b) {
                uint64_t bit = (w[i] >> b) & 1ULL;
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
#endif
    }

    ESLP_HD static constexpr u256 pow_u64(uint64_t base, int k) {
        u256 acc(1ULL);
        for (int i = 0; i < k; ++i) {
            acc = acc.mul_u64(base);
        }
        return acc;
    }

    std::string to_dec() const {
        if (is_zero()) return "0";
        u256 tmp = *this;
        std::string out;
        while (!tmp.is_zero()) {
            unsigned __int128 rem = 0;
            for (int i = 3; i >= 0; --i) {
                unsigned __int128 cur = (rem << 64) | tmp.w[i];
                tmp.w[i] = static_cast<uint64_t>(cur / 10ULL);
                rem = cur % 10ULL;
            }
            out.push_back(static_cast<char>('0' + static_cast<int>(rem)));
        }
        std::reverse(out.begin(), out.end());
        return out;
    }
};

} // namespace eslp
