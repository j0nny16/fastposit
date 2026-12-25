// portable_products.cpp: test suite runner for the matrix kernel without vector instructions
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
#define POSIT_BATCH_AVX2 0                 // as on a processor without AVX2
#include <universal/utility/directives.hpp>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>
#include <universal/number/posit/posit.hpp>
#include <universal/number/posit/batch.hpp>
#include <universal/verification/test_suite.hpp>

namespace {

	using namespace sw::universal;

	// operands of one kind: any encoding, values around 1 or of all sizes, many zeros, ties, NaR
	template<typename Posit>
	void fill(std::vector<Posit>& v, unsigned kind, std::mt19937_64& random) {
		std::normal_distribution<double> normal(0.0, 0.3);
		for (Posit& x : v) {
			switch (kind) {
			case 0: x.setbits(random()); if (x.isnar()) x = 0; break;
			case 1: x = normal(random); break;
			case 2: x = random() % 7u != 0u ? 0.0 : normal(random); break;
			case 3: x = double(int(random() % 9u) - 4) * 0.25; break;
			case 4: x = normal(random) * std::ldexp(1.0, int(random() % 30u) - 25); break;
			default: x.setbits(random()); if (random() % 40u == 0u) x.setnar(); break;
			}
		}
	}

	// matmul() against the quire
	template<unsigned nbits, unsigned es>
	int VerifyPortableProducts(bool reportTestCases, unsigned nrProducts) {
		using Posit = posit<nbits, es>;
		using View = posit_batch::matrix_view<Posit>;
		std::mt19937_64 random(100u * nbits + es);
		int nrOfFailedTests = 0;
		for (unsigned t = 0; t < nrProducts; ++t) {
			const std::size_t rows = 1u + random() % 11u, columns = 1u + random() % 11u, K = t % 10u == 0u ? 600u + random() % 600u : 1u + random() % 40u;
			std::vector<Posit> a(rows * K), b(K * columns), c(columns), out(rows * columns);
			fill(a, unsigned(random() % 6u), random);
			fill(b, unsigned(random() % 6u), random);
			fill(c, unsigned(random() % 6u), random);
			if (t % 5u == 1u) {                // sums that cancel
				const std::size_t half = K / 2u;
				for (std::size_t k = half; k < K; ++k) {
					for (std::size_t i = 0; i < rows; ++i) a[i * K + k] = -a[i * K + k - half];
					for (std::size_t j = 0; j < columns; ++j) b[k * columns + j] = b[(k - half) * columns + j];
				}
			}
			const bool addend = t % 3u != 0u;
			posit_batch::matmul(rows, columns, K, View{ a.data(), std::ptrdiff_t(K), 1 }, View{ b.data(), std::ptrdiff_t(columns), 1 }, addend ? c.data() : nullptr, out.data(), columns);
			for (std::size_t i = 0; i < rows; ++i) for (std::size_t j = 0; j < columns; ++j) {
				quire<Posit> q;
				if (addend) q = c[j];
				for (std::size_t k = 0; k < K; ++k) q += quire_mul(a[i * K + k], b[k * columns + j]);
				const Posit reference = quire_resolve(q);
				if (out[i * columns + j] != reference) {
					++nrOfFailedTests;
					if (reportTestCases) std::cout << "FAIL " << out[i * columns + j] << " != " << reference << '\n';
				}
			}
		}
		return nrOfFailedTests;
	}

}

// Regression testing guards: typically set by the cmake configuration, but MANUAL_TESTING is an override
#ifndef REGRESSION_LEVEL_OVERRIDE
#undef REGRESSION_LEVEL_1
#undef REGRESSION_LEVEL_4
#define REGRESSION_LEVEL_1 1
#define REGRESSION_LEVEL_4 0
#endif

int main()
try {
	std::string test_suite = "posit products without vector instructions";
	std::string test_tag = "portable products";
	bool reportTestCases = false;
	int nrOfFailedTestCases = 0;
	ReportTestSuiteHeader(test_suite, reportTestCases);

#if REGRESSION_LEVEL_1
	constexpr unsigned n = REGRESSION_LEVEL_4 ? 20000u : 600u;
	nrOfFailedTestCases += ReportTestResult(VerifyPortableProducts< 8, 0>(reportTestCases, n), "posit< 8,0>", test_tag);
	nrOfFailedTestCases += ReportTestResult(VerifyPortableProducts< 8, 1>(reportTestCases, n), "posit< 8,1>", test_tag);
	nrOfFailedTestCases += ReportTestResult(VerifyPortableProducts< 8, 2>(reportTestCases, n), "posit< 8,2>", test_tag);
	nrOfFailedTestCases += ReportTestResult(VerifyPortableProducts<16, 1>(reportTestCases, n), "posit<16,1>", test_tag);
	nrOfFailedTestCases += ReportTestResult(VerifyPortableProducts<16, 2>(reportTestCases, n), "posit<16,2>", test_tag);
	nrOfFailedTestCases += ReportTestResult(VerifyPortableProducts<32, 2>(reportTestCases, n), "posit<32,2>", test_tag);
#endif

	ReportTestSuiteResults(test_suite, nrOfFailedTestCases);
	return (nrOfFailedTestCases > 0 ? EXIT_FAILURE : EXIT_SUCCESS);
}
catch (char const* msg) {
	std::cerr << "Caught ad-hoc exception: " << msg << std::endl;
	return EXIT_FAILURE;
}
catch (const std::runtime_error& err) {
	std::cerr << "Caught runtime exception: " << err.what() << std::endl;
	return EXIT_FAILURE;
}
catch (...) {
	std::cerr << "Caught unknown exception" << std::endl;
	return EXIT_FAILURE;
}
