#include "mitm_engine.hpp"
#include <chrono>
#include <cstring>
#include <exception>
#include <fstream>
#include <iostream>

using namespace eslp;

static void usage(const char* prog) {
    std::cerr << "Usage: " << prog << " -k <exp> -m <lhs> -n <rhs> -H <bound> [--all-T] [--cap <entries>] [--threads <N>] [--out <file>]\n"
              << "  Requires: k >= 2, 1 <= m <= n, m + n <= 16, 2 <= H <= 65535, cap >= 1, 0 <= threads <= 4096, and (m + n) * H^k < 2^256.\n"
              << "  --all-T : simultaneously search all (m', T-m') with 1 <= m' <= m (sharing Side-2 tables!)\n";
}

int main(int argc, char** argv) {
    int k = 0, m = 0, n = 0;
    uint64_t H_in = 0;
    bool all_T = false;
    uint64_t cap_in = 15'000'000ULL;
    uint64_t threads_in = 0;
    std::string out_path;

    try {
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "-k") == 0 && i + 1 < argc) k = require_i32_strict(argv[++i]);
            else if (std::strcmp(argv[i], "-m") == 0 && i + 1 < argc) m = require_i32_strict(argv[++i]);
            else if (std::strcmp(argv[i], "-n") == 0 && i + 1 < argc) n = require_i32_strict(argv[++i]);
            else if (std::strcmp(argv[i], "-H") == 0 && i + 1 < argc) H_in = require_u64_strict(argv[++i]);
            else if (std::strcmp(argv[i], "--all-T") == 0) all_T = true;
            else if (std::strcmp(argv[i], "--cap") == 0 && i + 1 < argc) cap_in = require_u64_strict(argv[++i]);
            else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads_in = require_u64_strict(argv[++i]);
            else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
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

    if (k < 2 || m < 1 || n < m || n > 16 || (m + n) > 16 ||
        H_in < 2 || H_in > 65535 || cap_in < 1 || cap_in > static_cast<uint64_t>(SIZE_MAX) ||
        threads_in > 4096 ||
        !u256::fits_power_sum(H_in, k, static_cast<uint64_t>(m + n))) {
        std::cerr << "Error: eslp_cli requires k >= 2, 1 <= m <= n, m + n <= 16, "
                     "2 <= H <= 65535, cap >= 1, 0 <= threads <= 4096, and (m + n) * H^k < 2^256.\n";
        usage(argv[0]);
        return 1;
    }
    const uint32_t H = static_cast<uint32_t>(H_in);
    const size_t cap = static_cast<size_t>(cap_in);
    const unsigned threads = static_cast<unsigned>(threads_in);

    std::vector<std::pair<int, int>> targets;
    if (all_T) {
        int T = m + n;
        for (int m_cur = 1; m_cur <= m; ++m_cur) {
            targets.push_back({m_cur, T - m_cur});
        }
    } else {
        targets.push_back({m, n});
    }

    auto t0 = std::chrono::steady_clock::now();
    CpuMitmEngine engine(k, H, cap, threads);
    SearchStats stats = engine.run_exhaustive(targets, true);
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();

    std::cout << "=========================================================\n"
              << "[SUMMARY] Completed in " << sec << " s\n"
              << "  Side-2 tuples built : " << stats.side2_tuples_built
              << " (" << (stats.side2_tuples_built / std::max(1e-9, sec) / 1e6) << " M/s)\n"
              << "  Side-1 probes tested: " << stats.side1_probes_tested
              << " (" << (stats.side1_probes_tested / std::max(1e-9, sec) / 1e6) << " M/s)\n"
              << "  64-bit collisions   : " << stats.fp64_collisions << "\n"
              << "  Overflow re-slices  : " << stats.slice_overflow_retries << "\n"
              << "  Primitive solutions : " << stats.solutions.size() << "\n";

    for (const auto& sol : stats.solutions) {
        std::cout << "  " << sol.to_euler_string() << "  [H=" << sol.height() << "]\n";
    }

    if (!out_path.empty()) {
        std::ofstream ofs(out_path, std::ios::app);
        for (const auto& sol : stats.solutions) {
            ofs << sol.to_euler_string() << "\n";
        }
    }
    return 0;
}
