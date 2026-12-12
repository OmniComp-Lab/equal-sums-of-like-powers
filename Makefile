CXX      ?= clang++
CXXFLAGS ?= -std=c++20 -O3 -march=native -Wall -Wextra -pthread -Iinclude
NVCC     ?= nvcc
NVFLAGS  ?= -std=c++17 -O3 -Iinclude

all: bin/eslp_cli bin/fast_hunter bin/deeplll_descent bin/test_exactness

bin/deeplll_descent: src/deeplll_descent.cpp include/u256.hpp include/eslp_verify.hpp
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) src/deeplll_descent.cpp -o bin/deeplll_descent

bin/eslp_cli: src/eslp_cli.cpp include/u256.hpp include/eslp_verify.hpp include/fermat_sig.hpp include/mitm_engine.hpp
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) src/eslp_cli.cpp -o bin/eslp_cli

bin/fast_hunter: src/fast_hunter.cpp include/u256.hpp include/eslp_verify.hpp
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) src/fast_hunter.cpp -o bin/fast_hunter

bin/test_exactness: tests/test_exactness.cpp include/u256.hpp include/eslp_verify.hpp include/fermat_sig.hpp include/mitm_engine.hpp
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) tests/test_exactness.cpp -o bin/test_exactness

cuda: bin/cuda_eslp

bin/cuda_eslp: cuda/cuda_eslp.cu include/u256.hpp include/eslp_verify.hpp include/fermat_sig.hpp
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) cuda/cuda_eslp.cu -o bin/cuda_eslp

.PHONY: all cuda test clean _test_bin _test_verify _test_ss

ifeq ($(MAKELEVEL),0)
ifeq ($(findstring j,$(MAKEFLAGS)),)
test:
	@MAKEFLAGS= $(MAKE) --no-print-directory -j6 test
else
test: all _test_bin _test_verify _test_ss
endif
else
test: all _test_bin _test_verify _test_ss
endif

_test_ss:
	python3 scripts/singular_series.py > /dev/null

_test_verify:
	python3 scripts/verify.py
	python3 scripts/verify.py results/novel_primitive_identities.txt > /dev/null

_test_bin: all
	./bin/test_exactness
	rm -f /tmp/eslp_test_cli.txt && ./bin/eslp_cli -k 6 -m 3 -n 3 -H 25 --threads 2 --out /tmp/eslp_test_cli.txt > /dev/null && test -s /tmp/eslp_test_cli.txt && python3 scripts/verify.py /tmp/eslp_test_cli.txt > /dev/null && rm -f /tmp/eslp_test_cli.txt
	rm -f /tmp/eslp_test_hunter.txt && ./bin/fast_hunter -k 6 -m 3 -n 3 -H 23 -B 23 --rounds 1 --threads 2 --out /tmp/eslp_test_hunter.txt > /dev/null && test -s /tmp/eslp_test_hunter.txt && python3 scripts/verify.py /tmp/eslp_test_hunter.txt > /dev/null && rm -f /tmp/eslp_test_hunter.txt
	./bin/fast_hunter -k 12 -m 6 -n 8 -H 30 -B 8 --rounds 2 --threads 2 --out /tmp/eslp_test_hunter_smoke.txt > /dev/null
	./bin/fast_hunter -k 12 -m 6 -n 9 -H 30 -B 8 --rounds 2 --threads 2 --out /tmp/eslp_test_hunter_smoke.txt > /dev/null
	./bin/fast_hunter -k 12 -m 6 -n 10 -H 30 -B 8 --rounds 2 --threads 2 --out /tmp/eslp_test_hunter_smoke.txt > /dev/null
	./bin/fast_hunter -k 13 -m 8 -n 8 -H 30 -B 8 --rounds 2 --threads 2 --out /tmp/eslp_test_hunter_smoke.txt > /dev/null && rm -f /tmp/eslp_test_hunter_smoke.txt
	python3 scripts/gen_lattice_basis.py 12 12 /tmp/eslp_test_basis.txt > /dev/null && ./bin/deeplll_descent --basis /tmp/eslp_test_basis.txt --runs 2 --starts 2 --threads 2 --out /tmp/eslp_test_lat.txt --records /tmp/eslp_test_rec.txt > /dev/null && rm -f /tmp/eslp_test_basis.txt /tmp/eslp_test_lat.txt /tmp/eslp_test_rec.txt
	! ./bin/eslp_cli -k 4 -m 2 -n 2 -H -5 > /dev/null 2>&1
	! ./bin/eslp_cli -k 4 -m 2 -n 2 -H 2e3 > /dev/null 2>&1
	! ./bin/eslp_cli -k 4 -m 2 -n 2 -H 10 --threads -2 > /dev/null 2>&1
	! ./bin/fast_hunter -k 6 -m 3 -n 3 -H 20 -B 8 --rounds 1 --threads -2 > /dev/null 2>&1
	! ./bin/deeplll_descent --runs -5 > /dev/null 2>&1
	! ./bin/deeplll_descent --threads -2 > /dev/null 2>&1

clean:
	rm -rf bin
