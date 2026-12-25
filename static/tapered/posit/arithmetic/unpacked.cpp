// unpacked.cpp: test suite runner for posits that stay doubles between operations
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
#include <universal/utility/directives.hpp>
// the reference is the posit: a NaR has to come out as a NaR, not as an exception
#define POSIT_THROW_ARITHMETIC_EXCEPTION 0
#include <universal/number/posit/posit.hpp>
#include <universal/number/posit/unpacked.hpp>
#include <universal/verification/test_suite.hpp>
#include <cstdint>
#include <random>
#include <vector>

namespace {

	using namespace sw::universal;

	// constants need no code at run time
	constexpr unpacked<posit<16, 1>> half = 0.5, quarter = posit<16, 1>(0.25);
	static_assert(std::is_trivially_copyable_v<unpacked<posit<16, 1>>> && std::numeric_limits<unpacked<posit<16, 1>>>::is_specialized);

	/// any encoding, values around 1 whose sums and products are often ties, zero and NaR
	template<typename Posit>
	Posit Operand(std::mt19937_64& generator) {
		Posit p;
		switch (generator() % 8) {
		case 0: case 1: case 2: p.setbits(generator() & (~0ull >> (64 - std::min(64u, Posit::nbits)))); break;
		case 3: case 4: p = std::ldexp(double(1 + generator() % 63), int(generator() % 12) - 8); break;
		case 5: p = 1; for (int i = 0; i < 3; ++i) { if (generator() % 2) ++p; else --p; } break;
		default: p = std::normal_distribution<double>()(generator); break;
		}
		if (generator() % 50 == 0) p = 0;
		if (generator() % 100 == 0) p.setnar();
		return p;
	}

	/// a value that is not a posit shows in the difference
	template<typename Posit>
	bool Same(const unpacked<Posit>& result, const Posit& reference) {
		const Posit packed = result;
		return packed == reference && unpacked<Posit>(packed) == result && result.isnar() == reference.isnar() && (reference.isnar() || double(result) == double(reference));
	}

	/// every operation on a, b and c, in both types
	template<typename Posit>
	int VerifyOperands(bool reportTestCases, const Posit& a, const Posit& b, const Posit& c) {
		using Real = unpacked<Posit>;
		const Real x(a), y(b), z(c);
		int nrOfFailedTests = 0;
		auto check = [&](const char* operation, const Real& result, const Posit& reference) {
			if (Same(result, reference)) return;
			++nrOfFailedTests;
			if (reportTestCases) std::cerr << "FAIL " << operation << ' ' << to_binary(a) << ' ' << to_binary(b) << ' ' << to_binary(c) << ": " << to_binary(result.pack()) << " instead of " << to_binary(reference) << '\n';
		};
		check("a + b", x + y, a + b);
		check("a - b", x - y, a - b);
		check("a * b", x * y, a * b);
		check("a / b", x / y, a / b);
		check("fma(a, b, c)", fma(x, y, z), fma(a, b, c));
		check("a * b + c * a", fmma(x, y, z, x), fmma(a, b, c, a));
		check("a * b - c * c", fmma(x, y, z, z, false), fmma(a, b, c, c, false));
		check("sqrt(a)", sqrt(x), sqrt(a));
		check("-a", -x, -a);
		check("abs(a)", abs(x), abs(a));
		// in a chain, with posits and native numbers in between
		check("chain", (x * y + z) / (y * y + 1) - 0.5 * x, (a * b + c) / (b * b + Posit(1)) - Posit(0.5) * a);
		check("mixed", a * y + b * 2 - z, a * b + b * Posit(2) - c);
		Real v = x;
		v += y; v *= z; v -= x; v /= y;
		check("in place", v, ((a + b) * c - a) / b);
		if ((x < y) != (a < b) || (x > y) != (a > b) || (x <= y) != (a <= b) || (x >= y) != (a >= b) || (x == y) != (a == b) || (x != y) != (a != b)) {
			++nrOfFailedTests;
			if (reportTestCases) std::cerr << "FAIL comparison " << to_binary(a) << ' ' << to_binary(b) << '\n';
		}
		if (x.iszero() != a.iszero() || x.isnar() != a.isnar() || x.isneg() != a.isneg()) ++nrOfFailedTests;
		return nrOfFailedTests;
	}

	template<typename Posit>
	int VerifyUnpacked(bool reportTestCases, std::size_t nrOfRandoms) {
		std::mt19937_64 generator(1);
		int nrOfFailedTests = 0;
		if constexpr (Posit::nbits <= 8) {                                       // all pairs
			constexpr unsigned count = 1u << Posit::nbits;
			for (unsigned i = 0; i < count; ++i) for (unsigned j = 0; j < count; ++j) {
				Posit a, b; a.setbits(i); b.setbits(j);
				nrOfFailedTests += VerifyOperands(reportTestCases, a, b, Operand<Posit>(generator));
			}
		}
		for (std::size_t i = 0; i < nrOfRandoms; ++i) {
			const Posit a = Operand<Posit>(generator), b = Operand<Posit>(generator), c = Operand<Posit>(generator);
			nrOfFailedTests += VerifyOperands(reportTestCases, a, b, c);
		}
		if (!(half * half == quarter)) ++nrOfFailedTests;
		return ReportTestResult(nrOfFailedTests, type_tag(Posit()), "unpacked");
	}

	/// the mathematical functions, for arguments among which 0 appears as -0
	template<typename Posit>
	int VerifyFunctions(bool reportTestCases, std::size_t nrOfRandoms) {
		using Real = unpacked<Posit>;
		std::mt19937_64 generator(2);
		int nrOfFailedTests = 0;
		for (std::size_t i = 0; i < nrOfRandoms; ++i) {
			const Posit a = Operand<Posit>(generator), b = Operand<Posit>(generator);
			const Real x = -Real(-a), y = -Real(-b);
			auto check = [&](const char* function, const Real& result, const Posit& reference) {
				if (Same(result, reference)) return;
				++nrOfFailedTests;
				if (reportTestCases) std::cerr << "FAIL " << function << ' ' << to_binary(a) << ' ' << to_binary(b) << ": " << to_binary(result.pack()) << " instead of " << to_binary(reference) << '\n';
			};
			#define VERIFY(function) check(#function, function(x), function(a));
			VERIFY(exp) VERIFY(exp2) VERIFY(exp10) VERIFY(expm1) VERIFY(log) VERIFY(log2) VERIFY(log10) VERIFY(log1p)
			VERIFY(sin) VERIFY(cos) VERIFY(tan) VERIFY(cot) VERIFY(sec) VERIFY(csc) VERIFY(asin) VERIFY(acos) VERIFY(atan)
			VERIFY(sinh) VERIFY(cosh) VERIFY(tanh) VERIFY(asinh) VERIFY(acosh) VERIFY(atanh)
			VERIFY(erf) VERIFY(erfc) VERIFY(tgamma) VERIFY(lgamma) VERIFY(floor) VERIFY(ceil) VERIFY(trunc) VERIFY(round) VERIFY(frac)
			#undef VERIFY
			#define VERIFY(function) check(#function, function(x, y), function(a, b));
			VERIFY(pow) VERIFY(atan2) VERIFY(hypot) VERIFY(fmod) VERIFY(remainder) VERIFY(min) VERIFY(max) VERIFY(copysign)
			#undef VERIFY
			const int n = int(i % 17) - 8;
			check("pow with an integer", pow(x, n), pow(a, n));
			check("pow with a double", pow(x, 0.1 * n), pow(a, 0.1 * n));
		}
		return ReportTestResult(nrOfFailedTests, type_tag(Posit()), "functions of unpacked");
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
	std::string test_suite  = "unpacked posit validation";
	bool reportTestCases    = false;
	int nrOfFailedTestCases = 0;

	ReportTestSuiteHeader(test_suite, reportTestCases);

#if MANUAL_TESTING
	nrOfFailedTestCases += VerifyUnpacked<posit<16, 1>>(true, 10000);
	ReportTestSuiteResults(test_suite, nrOfFailedTestCases);
	return EXIT_SUCCESS;
#else

#if REGRESSION_LEVEL_1
	nrOfFailedTestCases += VerifyUnpacked<posit< 8, 0>>(reportTestCases, 100000);
	nrOfFailedTestCases += VerifyUnpacked<posit< 8, 2>>(reportTestCases, 100000);
	nrOfFailedTestCases += VerifyUnpacked<posit<16, 1>>(reportTestCases, 100000);
	nrOfFailedTestCases += VerifyUnpacked<posit<16, 2>>(reportTestCases, 100000);
	nrOfFailedTestCases += VerifyUnpacked<posit<32, 2>>(reportTestCases, 100000);
	nrOfFailedTestCases += VerifyFunctions<posit< 8, 2>>(reportTestCases, 10000);
	nrOfFailedTestCases += VerifyFunctions<posit<16, 1>>(reportTestCases, 10000);
	nrOfFailedTestCases += VerifyFunctions<posit<16, 2>>(reportTestCases, 10000);
	nrOfFailedTestCases += VerifyFunctions<posit<32, 2>>(reportTestCases, 10000);
#endif

#if REGRESSION_LEVEL_2
	nrOfFailedTestCases += VerifyUnpacked<posit< 5, 2>>(reportTestCases, 100000);
	nrOfFailedTestCases += VerifyUnpacked<posit< 9, 1>>(reportTestCases, 100000);
	nrOfFailedTestCases += VerifyUnpacked<posit<12, 1>>(reportTestCases, 100000);
	nrOfFailedTestCases += VerifyUnpacked<posit<24, 4>>(reportTestCases, 100000);
	nrOfFailedTestCases += VerifyUnpacked<posit<28, 0, std::uint32_t>>(reportTestCases, 100000);
	nrOfFailedTestCases += VerifyUnpacked<posit<32, 0>>(reportTestCases, 100000);
	nrOfFailedTestCases += VerifyFunctions<posit<10, 0>>(reportTestCases, 10000);
	nrOfFailedTestCases += VerifyFunctions<posit<12, 1>>(reportTestCases, 10000);
	nrOfFailedTestCases += VerifyFunctions<posit<24, 4>>(reportTestCases, 1000);
	nrOfFailedTestCases += VerifyFunctions<posit<32, 0>>(reportTestCases, 10000);
#endif

#if REGRESSION_LEVEL_3
	// more than a double holds: unpacked is the posit itself
	nrOfFailedTestCases += VerifyUnpacked<posit<32, 6>>(reportTestCases, 10000);
	nrOfFailedTestCases += VerifyUnpacked<posit<40, 2>>(reportTestCases, 10000);
	nrOfFailedTestCases += VerifyUnpacked<posit<64, 3>>(reportTestCases, 10000);
	nrOfFailedTestCases += VerifyFunctions<posit<40, 2>>(reportTestCases, 100);
#endif

#if REGRESSION_LEVEL_4
	nrOfFailedTestCases += VerifyUnpacked<posit<16, 1>>(reportTestCases, 10000000);
	nrOfFailedTestCases += VerifyUnpacked<posit<16, 2>>(reportTestCases, 10000000);
	nrOfFailedTestCases += VerifyUnpacked<posit<32, 2>>(reportTestCases, 10000000);
	nrOfFailedTestCases += VerifyFunctions<posit<16, 1>>(reportTestCases, 1000000);
	nrOfFailedTestCases += VerifyFunctions<posit<32, 2>>(reportTestCases, 1000000);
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
