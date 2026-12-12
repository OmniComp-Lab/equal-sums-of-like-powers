#pragma once
#include "u256.hpp"
#include <algorithm>
#include <climits>
#include <cstdint>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace eslp {

// Strict unsigned 64-bit decimal parser: accepts only non-empty strings of ASCII digits '0'..'9'
// with no leading/trailing whitespace, signs ('+'/'-'), or trailing junk, and rejects > UINT64_MAX.
inline bool parse_u64_strict(const std::string& s, uint64_t& out) {
    if (s.empty()) return false;
    uint64_t acc = 0;
    for (char ch : s) {
        if (ch < '0' || ch > '9') return false;
        const uint64_t d = static_cast<uint64_t>(ch - '0');
        if (acc > (UINT64_MAX - d) / 10ULL) return false;
        acc = acc * 10ULL + d;
    }
    out = acc;
    return true;
}

// Strict signed 32-bit decimal parser: accepts optional single leading '-' followed by >= 1
// ASCII digits '0'..'9' (no '+', whitespace, or trailing junk), and rejects outside [INT32_MIN, INT32_MAX].
inline bool parse_i32_strict(const std::string& s, int& out) {
    if (s.empty()) return false;
    size_t idx = 0;
    bool neg = false;
    if (s[0] == '-') {
        neg = true;
        idx = 1;
        if (idx == s.size()) return false;
    }
    const uint64_t limit = neg
        ? (static_cast<uint64_t>(INT32_MAX) + 1ULL)
        : static_cast<uint64_t>(INT32_MAX);
    uint64_t acc = 0;
    for (; idx < s.size(); ++idx) {
        const char ch = s[idx];
        if (ch < '0' || ch > '9') return false;
        const uint64_t d = static_cast<uint64_t>(ch - '0');
        if (acc > (limit - d) / 10ULL) return false;
        acc = acc * 10ULL + d;
    }
    if (neg) {
        out = (acc == static_cast<uint64_t>(INT32_MAX) + 1ULL)
            ? INT32_MIN
            : -static_cast<int>(acc);
    } else {
        out = static_cast<int>(acc);
    }
    return true;
}

inline uint64_t require_u64_strict(const char* s) {
    uint64_t v = 0;
    if (s == nullptr || !parse_u64_strict(std::string(s), v)) {
        throw std::invalid_argument(s ? s : "<null>");
    }
    return v;
}

inline int require_i32_strict(const char* s) {
    int v = 0;
    if (s == nullptr || !parse_i32_strict(std::string(s), v)) {
        throw std::invalid_argument(s ? s : "<null>");
    }
    return v;
}

struct VerifiedSolution {
    int k;
    std::vector<uint32_t> lhs; // sorted descending
    std::vector<uint32_t> rhs; // sorted descending

    bool operator==(const VerifiedSolution& o) const {
        if (k != o.k) return false;
        if (lhs == o.lhs && rhs == o.rhs) return true;
        if (lhs.size() == o.rhs.size() && lhs == o.rhs && rhs == o.lhs) return true;
        return false;
    }

    uint32_t height() const {
        uint32_t h = 0;
        for (uint32_t x : lhs) h = std::max(h, x);
        for (uint32_t x : rhs) h = std::max(h, x);
        return h;
    }

    // Format in Meyrignac euler.free.fr notation: (k,m,n) a1+a2*2+...=b1+...
    std::string to_euler_string() const {
        auto fmt_side = [](const std::vector<uint32_t>& v) {
            std::ostringstream oss;
            size_t i = 0;
            while (i < v.size()) {
                size_t j = i + 1;
                while (j < v.size() && v[j] == v[i]) ++j;
                if (i > 0) oss << "+";
                oss << v[i];
                if (j - i > 1) oss << "*" << (j - i);
                i = j;
            }
            return oss.str();
        };
        std::ostringstream out;
        out << "(" << k << "," << lhs.size() << "," << rhs.size() << ") "
            << fmt_side(lhs) << "=" << fmt_side(rhs);
        return out.str();
    }
};

// Cancels any common bases between raw_lhs and raw_rhs, orients m <= n,
// checks exact 256-bit equality and primitivity (gcd == 1).
// Returns true iff (raw_lhs, raw_rhs) reduces to a genuine primitive (k, target_m, target_n) solution!
inline bool canonicalize_and_verify(
    int k,
    std::vector<uint32_t> raw_lhs,
    std::vector<uint32_t> raw_rhs,
    int target_m,
    int target_n,
    VerifiedSolution& out_sol)
{
    if (k < 1 || raw_lhs.empty() || raw_rhs.empty()) return false;
    for (uint32_t x : raw_lhs) if (x == 0) return false;
    for (uint32_t x : raw_rhs) if (x == 0) return false;

    std::sort(raw_lhs.begin(), raw_lhs.end(), std::greater<uint32_t>());
    std::sort(raw_rhs.begin(), raw_rhs.end(), std::greater<uint32_t>());

    // Cancel common bases (multiset intersection removal)
    std::vector<uint32_t> cl, cr;
    size_t i = 0, j = 0;
    while (i < raw_lhs.size() && j < raw_rhs.size()) {
        if (raw_lhs[i] == raw_rhs[j]) {
            ++i;
            ++j;
        } else if (raw_lhs[i] > raw_rhs[j]) {
            cl.push_back(raw_lhs[i++]);
        } else {
            cr.push_back(raw_rhs[j++]);
        }
    }
    while (i < raw_lhs.size()) cl.push_back(raw_lhs[i++]);
    while (j < raw_rhs.size()) cr.push_back(raw_rhs[j++]);

    if (cl.empty() || cr.empty()) return false;

    // Ensure lhs has <= terms than rhs; if equal term counts, put larger leading term on lhs
    if (cl.size() > cr.size() || (cl.size() == cr.size() && cl < cr)) {
        std::swap(cl, cr);
    }

    if (static_cast<int>(cl.size()) != target_m || static_cast<int>(cr.size()) != target_n) {
        return false;
    }

    // Disjointness of base sets (no base may remain on both sides)
    for (uint32_t x : cl) {
        if (std::binary_search(cr.begin(), cr.end(), x, std::greater<uint32_t>())) {
            return false;
        }
    }

    // Primitivity check: gcd of all bases == 1
    uint32_t g = 0;
    for (uint32_t x : cl) g = std::gcd(g, x);
    for (uint32_t x : cr) g = std::gcd(g, x);
    if (g != 1) return false;

    // Exact 256-bit sum of k-th powers check (guarded against 256-bit wrap-around)
    const uint32_t max_b = std::max(cl.front(), cr.front());
    if (!u256::fits_power_sum(max_b, k, std::max(cl.size(), cr.size()))) {
        return false;
    }
    u256 sum_l(0), sum_r(0);
    for (uint32_t x : cl) sum_l += u256::pow_u64(x, k);
    for (uint32_t y : cr) sum_r += u256::pow_u64(y, k);
    if (sum_l != sum_r) return false;

    out_sol.k = k;
    out_sol.lhs = std::move(cl);
    out_sol.rhs = std::move(cr);
    return true;
}

} // namespace eslp
