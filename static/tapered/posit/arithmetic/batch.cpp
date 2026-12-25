// batch.cpp: test suite runner for the operations on arrays and matrices of posits
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
#include <universal/utility/directives.hpp>
// the reference is the scalar operator, or the quire: a NaR has to come out as a NaR, not as an exception
#define POSIT_THROW_ARITHMETIC_EXCEPTION 0
#include <universal/number/posit/posit.hpp>
#include <universal/number/posit/batch.hpp>
#include <universal/verification/test_suite.hpp>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace {

	using namespace sw::universal;

	/// posits of every kind: any encoding, values around 1, zeros, NaR, and pairs whose sum or product is
	/// often a tie
	template<typename Posit>
	std::vector<Posit> Operands(std::size_t n, unsigned seed, bool withNaR) {
		std::mt19937_64 generator(seed);
		std::normal_distribution<double> normal(0.0, 1.0);
		std::vector<Posit> x(n);
		for (Posit& p : x) {
			switch (generator() % 4) {
			case 0: p.setbits(generator() & (~0ull >> (64 - Posit::nbits))); break;
			case 1: p = 1.0 + 0.125 * double(generator() % 8); break;
			default: p = normal(generator); break;
			}
			if (generator() % 50 == 0) p = 0;
			if (withNaR && generator() % 100 == 0) p.setnar();
			if (!withNaR && p.isnar()) p = 1;
		}
		return x;
	}

	template<typename Posit>
	int Compare(const char* operation, const std::vector<Posit>& result, const std::vector<Posit>& reference, bool reportTestCases) {
		int nrOfFailedTests = 0;
		for (std::size_t i = 0; i < result.size(); ++i) {
			if (result[i] == reference[i]) continue;
			++nrOfFailedTests;
			if (reportTestCases) std::cerr << "FAIL " << operation << " element " << i << ": " << to_binary(result[i]) << " instead of " << to_binary(reference[i]) << '\n';
		}
		return nrOfFailedTests;
	}

	/// a conversion of an array against that of its elements
	template<typename To, typename From>
	int VerifyBatchConversion(const char* operation, const std::vector<From>& a, bool reportTestCases) {
		int nrOfFailedTests = 0;
		std::vector<To> r(a.size());
		posit_batch::convert(a.size(), a.data(), r.data());
		for (std::size_t i = 0; i < a.size(); ++i) {
			const To reference(a[i]);
			if (r[i] == reference || (r[i] != r[i] && reference != reference)) continue;
			++nrOfFailedTests;
			if (reportTestCases) std::cerr << "FAIL " << operation << " element " << i << ": " << r[i] << " instead of " << reference << '\n';
		}
		return nrOfFailedTests;
	}

	/// add, sub, mul, div, sqrt, fma, fmma and conversions of arrays against the scalar operators
	template<typename Posit>
	int VerifyBatchElementwise(bool reportTestCases, std::size_t nrOfRandoms) {
		std::vector<Posit> a, b;
		if constexpr (Posit::nbits == 8) {                                       // all pairs
			for (unsigned i = 0; i < 256; ++i) for (unsigned j = 0; j < 256; ++j) {
				Posit x, y; x.setbits(i); y.setbits(j);
				a.push_back(x); b.push_back(y);
			}
		}
		else {
			a = Operands<Posit>(nrOfRandoms, 1, true);
			b = Operands<Posit>(nrOfRandoms, 2, true);
		}
		const std::size_t n = a.size();
		const std::vector<Posit> c = Operands<Posit>(n, 3, true);
		std::vector<Posit> r(n), reference(n);
		int nrOfFailedTests = 0;

		const Posit scale = b[n / 3], other = c[n / 2];
		auto check = [&](const char* operation, auto batch, auto scalar) {
			batch();
			for (std::size_t i = 0; i < n; ++i) reference[i] = scalar(i);
			nrOfFailedTests += Compare(operation, r, reference, reportTestCases);
		};
		check("a + b", [&] { posit_batch::add(n, a.data(), b.data(), r.data()); }, [&](std::size_t i) { return a[i] + b[i]; });
		check("a - b", [&] { posit_batch::sub(n, a.data(), b.data(), r.data()); }, [&](std::size_t i) { return a[i] - b[i]; });
		check("a * b", [&] { posit_batch::mul(n, a.data(), b.data(), r.data()); }, [&](std::size_t i) { return a[i] * b[i]; });
		check("a / b", [&] { posit_batch::div(n, a.data(), b.data(), r.data()); }, [&](std::size_t i) { return a[i] / b[i]; });
		check("a * scale", [&] { posit_batch::mul(n, a.data(), scale, r.data()); }, [&](std::size_t i) { return a[i] * scale; });
		check("sqrt(a)", [&] { posit_batch::sqrt(n, a.data(), r.data()); }, [&](std::size_t i) { return sqrt(a[i]); });
		check("a * b + c", [&] { posit_batch::fma(n, a.data(), b.data(), c.data(), r.data()); }, [&](std::size_t i) { return fma(a[i], b[i], c[i]); });
		check("a * scale + c", [&] { posit_batch::fma(n, a.data(), scale, c.data(), r.data()); }, [&](std::size_t i) { return fma(a[i], scale, c[i]); });
		check("a * scale + other", [&] { posit_batch::fma(n, a.data(), scale, other, r.data()); }, [&](std::size_t i) { return fma(a[i], scale, other); });
		check("a * scale + b * other", [&] { posit_batch::fmma(n, a.data(), scale, b.data(), other, r.data()); },
		      [&](std::size_t i) { return fmma(a[i], scale, b[i], other); });

		nrOfFailedTests += VerifyBatchConversion<float>("to float", a, reportTestCases);
		nrOfFailedTests += VerifyBatchConversion<double>("to double", a, reportTestCases);
		nrOfFailedTests += VerifyBatchConversion<posit<8, 1>>("to posit<8,1>", a, reportTestCases);
		nrOfFailedTests += VerifyBatchConversion<posit<16, 2>>("to posit<16,2>", a, reportTestCases);
		nrOfFailedTests += VerifyBatchConversion<posit<32, 2>>("to posit<32,2>", a, reportTestCases);
		// posits, numbers next to them, and numbers halfway between two of them
		std::vector<double> d{ 0.0, -0.0, 1.0e-320, -1.0e-320, 1.0e300, -1.0e300, HUGE_VAL, -HUGE_VAL, std::nan(""), std::nan("1"), -std::nan("2") };
		for (std::size_t i = 0; i < n; ++i) {
			Posit next = a[i];
			++next;
			d.push_back(i % 2 == 0 ? (double(a[i]) + double(next)) / 2.0 : double(a[i]) * (1.0 + double(i % 5) * 1.0e-9));
		}
		nrOfFailedTests += VerifyBatchConversion<Posit>("from double", d, reportTestCases);
		nrOfFailedTests += VerifyBatchConversion<Posit>("from float", std::vector<float>(d.begin(), d.end()), reportTestCases);
		// arrays shorter than a vector, and the end of longer ones
		for (std::size_t length = 0; length < 40; ++length) {
			const Posit guard(3);
			r[length] = guard;
			posit_batch::add(length, a.data() + 1, b.data() + 2, r.data());
			for (std::size_t i = 0; i < length; ++i) nrOfFailedTests += !(r[i] == a[i + 1] + b[i + 2]);
			nrOfFailedTests += !(r[length] == guard);
		}
		return nrOfFailedTests;
	}

	/// matrix products and dot products against the quire
	template<typename Posit>
	int VerifyBatchProducts(bool reportTestCases, unsigned nrOfRounds) {
		std::mt19937_64 generator(4);
		int nrOfFailedTests = 0;
		for (unsigned round = 0; round < nrOfRounds; ++round) {
			const std::size_t rows = 1 + generator() % 14, columns = 1 + generator() % 20, K = 1 + generator() % (round % 8 == 0 ? 600 : 40);
			const bool withNaR = round % 5 == 0;
			std::vector<Posit> a = Operands<Posit>(rows * K, round, withNaR), b = Operands<Posit>(K * columns, round + 1000, withNaR);
			const std::vector<Posit> c = Operands<Posit>(columns, round + 2000, withNaR);
			if (K > 2 && round % 3 == 0) {                                       // sums that cancel
				for (std::size_t i = 0; i < rows; ++i) a[i * K + 1] = -a[i * K];
				for (std::size_t j = 0; j < columns; ++j) b[columns + j] = b[j];
			}
			std::vector<Posit> r(rows * columns), reference(rows * columns);
			using View = posit_batch::matrix_view<Posit>;
			posit_batch::matmul(rows, columns, K, View{ a.data(), std::ptrdiff_t(K), 1 }, View{ b.data(), std::ptrdiff_t(columns), 1 }, c.data(), r.data(), columns);
			for (std::size_t i = 0; i < rows; ++i) {
				for (std::size_t j = 0; j < columns; ++j) {
					quire<Posit> q;
					q = c[j];
					for (std::size_t k = 0; k < K; ++k) q += quire_mul(a[i * K + k], b[k * columns + j]);
					reference[i * columns + j] = quire_resolve(q);
				}
			}
			nrOfFailedTests += Compare("a b + c", r, reference, reportTestCases);

			// one row times one column, and times itself
			quire<Posit> q, square;
			for (std::size_t k = 0; k < K; ++k) { q += quire_mul(a[k], b[k * columns]); square += quire_mul(a[k], a[k]); }
			nrOfFailedTests += Compare<Posit>("fdp", { posit_batch::fdp(K, a.data(), 1, b.data(), columns), posit_batch::fdp(K, a.data(), a.data()) },
			                                  { quire_resolve(q), quire_resolve(square) }, reportTestCases);
		}
		return nrOfFailedTests;
	}

	template<typename Posit>
	int VerifyBatch(bool reportTestCases, std::size_t nrOfRandoms, unsigned nrOfRounds) {
		int nrOfFailedTestCases = 0;
		const std::string tag = type_tag(Posit());
		nrOfFailedTestCases += ReportTestResult(VerifyBatchElementwise<Posit>(reportTestCases, nrOfRandoms), tag, "array operations");
		nrOfFailedTestCases += ReportTestResult(VerifyBatchProducts<Posit>(reportTestCases, nrOfRounds), tag, "matrix products");
		return nrOfFailedTestCases;
	}
}

// Regression testing guards: typically set by the cmake configuration, but MANUAL_TESTING is an override
#define MANUAL_TESTING 0
// REGRESSION_LEVEL_OVERRIDE is set by the cmake file to drive a specific regression intensity
// It is the responsibility of the regression test to organize the tests in a quartile progression.
//#undef REGRESSION_LEVEL_OVERRIDE
#ifndef REGRESSION_LEVEL_OVERRIDE
#undef REGRESSION_LEVEL_1
#undef REGRESSION_LEVEL_2
#undef REGRESSION_LEVEL_3
#undef REGRESSION_LEVEL_4
#define REGRESSION_LEVEL_1 1
#define REGRESSION_LEVEL_2 1
#define REGRESSION_LEVEL_3 1
#define REGRESSION_LEVEL_4 1
#endif

int main()
try {
	std::string test_suite  = "posit batch operations validation";
	bool reportTestCases    = false;
	int nrOfFailedTestCases = 0;

	ReportTestSuiteHeader(test_suite, reportTestCases);

#if MANUAL_TESTING
	nrOfFailedTestCases += VerifyBatch<posit<16, 1>>(true, 10000, 100);
	ReportTestSuiteResults(test_suite, nrOfFailedTestCases);
	return EXIT_SUCCESS;
#else

#if REGRESSION_LEVEL_1
	nrOfFailedTestCases += VerifyBatch<posit< 8, 0>>(reportTestCases, 0, 100);
	nrOfFailedTestCases += VerifyBatch<posit< 8, 2>>(reportTestCases, 0, 100);
	nrOfFailedTestCases += VerifyBatch<posit<16, 1>>(reportTestCases, 100000, 100);
	nrOfFailedTestCases += VerifyBatch<posit<16, 2>>(reportTestCases, 100000, 100);
	nrOfFailedTestCases += VerifyBatch<posit<32, 2>>(reportTestCases, 100000, 100);
#endif

#if REGRESSION_LEVEL_2
	nrOfFailedTestCases += VerifyBatch<posit< 8, 1>>(reportTestCases, 0, 100);
	nrOfFailedTestCases += VerifyBatch<posit< 8, 3>>(reportTestCases, 0, 100);
	nrOfFailedTestCases += VerifyBatch<posit<16, 3, std::uint16_t>>(reportTestCases, 100000, 100);
	nrOfFailedTestCases += VerifyBatch<posit<32, 0>>(reportTestCases, 100000, 100);
	nrOfFailedTestCases += VerifyBatch<posit<32, 3, std::uint32_t>>(reportTestCases, 100000, 100);
#endif

#if REGRESSION_LEVEL_3
	// without vector code: the functions loop over the scalar operators
	nrOfFailedTestCases += VerifyBatch<posit<10, 1>>(reportTestCases, 100000, 100);
	nrOfFailedTestCases += VerifyBatch<posit<24, 1>>(reportTestCases, 100000, 100);
#endif

#if REGRESSION_LEVEL_4
	nrOfFailedTestCases += VerifyBatch<posit<16, 1>>(reportTestCases, 3000000, 2000);
	nrOfFailedTestCases += VerifyBatch<posit<16, 2>>(reportTestCases, 3000000, 2000);
	nrOfFailedTestCases += VerifyBatch<posit<32, 2>>(reportTestCases, 3000000, 2000);
#endif

	ReportTestSuiteResults(test_suite, nrOfFailedTestCases);
	return (nrOfFailedTestCases > 0 ? EXIT_FAILURE : EXIT_SUCCESS);

#endif  // MANUAL_TESTING
}
catch (char const* msg) {
	std::cerr << msg << std::endl;
	return EXIT_FAILURE;
}
catch (const std::runtime_error& err) {
	std::cerr << "Uncaught runtime exception: " << err.what() << std::endl;
	return EXIT_FAILURE;
}
catch (...) {
	std::cerr << "Caught unknown exception" << std::endl;
	return EXIT_FAILURE;
}
