// batch_functions.cpp: test suite runner for the mathematical functions of posit arrays
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
#include <universal/utility/directives.hpp>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <universal/number/posit/posit.hpp>
#include <universal/number/posit/batch.hpp>
#include <universal/verification/test_suite.hpp>

// A function of an array returns what the function of one posit returns for each element, bit for bit. The functions of
// one posit are verified against efloat in elementary.cpp

namespace {

	using namespace sw::universal;

	template<typename Posit>
	Posit Make(std::uint64_t encoding) {
		Posit p;
		p.setbits(encoding);
		return p;
	}

	// n posits: every encoding in turn if there are few, or random ones, half of them around 1. One in 16 is 0 or NaR
	template<typename Posit>
	std::vector<Posit> Arguments(std::size_t n, std::uint64_t seed) {
		std::mt19937_64 rng(seed);
		std::vector<Posit> x(n);
		for (std::size_t i = 0; i < n; ++i) {
			const std::uint64_t r = rng();
			if (n == (std::size_t(1) << Posit::nbits)) x[i] = Make<Posit>(i);
			else if (r % 32u < 2u) x[i] = (r % 32u == 0u) ? Posit(0) : Posit(SpecificValue::nar);
			else if (r % 2u == 0u) x[i] = Posit(std::ldexp(double(r >> 11) * 0x1p-53 + 1.0, int((r >> 1) % 9u) - 5) * ((r & 32u) ? -1.0 : 1.0));
			else x[i] = Make<Posit>(r >> 8);
		}
		return x;
	}

	template<typename Posit>
	class ArrayCheck {
	public:
		explicit ArrayCheck(bool report) : reportTestCases(report) {}
		int failures() const { return fails; }

		// f(array) against f(posit), for elements [offset, offset + n) of x: to another array, whose next element has to stay,
		// and in place
		template<typename Array, typename Single>
		void unary(const char* fn, Array&& array, Single&& single, const std::vector<Posit>& x, std::size_t offset, std::size_t n) {
			std::vector<Posit> r(n + 1u, guard), same(x);
			array(n, x.data() + offset, r.data());
			array(n, same.data() + offset, same.data() + offset);
			for (std::size_t i = 0; i < n; ++i) {
				const Posit want(single(x[offset + i]));
				compare(fn, x[offset + i], r[i], want);
				compare(fn, x[offset + i], same[offset + i], want);
			}
			compare(fn, guard, r[n], guard);
		}
		// the same for f(x[i], y[i]), and for f(x[i], value) with one of the y for all elements
		template<typename Array, typename Value, typename Single>
		void binary(const char* fn, Array&& array, Value&& with_value, Single&& single, const std::vector<Posit>& x, const std::vector<Posit>& y, std::size_t offset, std::size_t n) {
			std::vector<Posit> r(n + 1u, guard), first(x), second(y), all(n + 1u, guard);
			const Posit value = y[offset + n / 2u];
			array(n, x.data() + offset, y.data() + offset, r.data());
			array(n, first.data() + offset, y.data() + offset, first.data() + offset);
			array(n, x.data() + offset, second.data() + offset, second.data() + offset);
			with_value(n, x.data() + offset, value, all.data());
			for (std::size_t i = 0; i < n; ++i) {
				const Posit want(single(x[offset + i], y[offset + i]));
				compare(fn, x[offset + i], r[i], want);
				compare(fn, x[offset + i], first[offset + i], want);
				compare(fn, x[offset + i], second[offset + i], want);
				compare(fn, x[offset + i], all[i], Posit(single(x[offset + i], value)));
			}
			compare(fn, guard, r[n], guard);
			compare(fn, guard, all[n], guard);
		}

	private:
		void compare(const char* fn, const Posit& x, const Posit& got, const Posit& want) {
			if (got == want) return;
			++fails;
			if (reportTestCases) std::cerr << "FAIL " << fn << '(' << to_binary(x) << ") = " << to_binary(got) << " want " << to_binary(want) << '\n';
		}
		bool reportTestCases;
		int  fails = 0;
		const Posit guard = Posit(3);
	};

	// all functions of elements [offset, offset + n)
	template<typename Posit>
	void VerifyFunctions(ArrayCheck<Posit>& check, const std::vector<Posit>& x, const std::vector<Posit>& y, std::size_t offset, std::size_t n) {
		#define UNARY(f)  check.unary(#f, [](std::size_t k, const Posit* a, Posit* r) { posit_batch::f(k, a, r); }, [](const Posit& a) { return f(a); }, x, offset, n);
		#define BINARY(f) check.binary(#f, [](std::size_t k, const Posit* a, const Posit* b, Posit* r) { posit_batch::f(k, a, b, r); }, \
			[](std::size_t k, const Posit* a, const Posit& b, Posit* r) { posit_batch::f(k, a, b, r); }, [](const Posit& a, const Posit& b) { return f(a, b); }, x, y, offset, n);
		UNARY(exp)   UNARY(exp2)  UNARY(exp10) UNARY(expm1)
		UNARY(log)   UNARY(log2)  UNARY(log10) UNARY(log1p)
		UNARY(sin)   UNARY(cos)   UNARY(tan)   UNARY(asin)  UNARY(acos)  UNARY(atan)
		UNARY(sinh)  UNARY(cosh)  UNARY(tanh)  UNARY(asinh) UNARY(acosh) UNARY(atanh)
		UNARY(floor) UNARY(ceil)  UNARY(trunc) UNARY(round)
		BINARY(pow)  BINARY(atan2) BINARY(hypot)
		#undef UNARY
		#undef BINARY
	}

	// one long array, and every length up to 40 at every offset from a vector's start
	template<typename Posit>
	int VerifyArrays(bool reportTestCases, std::size_t n) {
		ArrayCheck<Posit> check(reportTestCases);
		std::vector<Posit> x = Arguments<Posit>(n, 1), y = Arguments<Posit>(n + 1u, 2);
		for (std::size_t i = 0; i < n; i += 3u) y[i] = Posit(double(int(i / 3u % 13u) - 6) * 0.5);      // powers that are often exact
		y.resize(n);
		VerifyFunctions(check, x, y, 0, n);
		x = Arguments<Posit>(48, 3);
		y = Arguments<Posit>(48, 4);
		for (std::size_t length = 0; length <= 40u; ++length) VerifyFunctions(check, x, y, length % 8u, length);
		return check.failures();
	}

}  // namespace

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
	std::string test_suite  = "posit functions of arrays";
	std::string test_tag    = "arrays";
	bool reportTestCases    = false;
	int nrOfFailedTestCases = 0;

	ReportTestSuiteHeader(test_suite, reportTestCases);

#if MANUAL_TESTING

	nrOfFailedTestCases += ReportTestResult(VerifyArrays<posit<16, 1>>(true, 1u << 16), "posit<16,1>", test_tag);

	ReportTestSuiteResults(test_suite, nrOfFailedTestCases);
	return EXIT_SUCCESS;   // ignore failures
#else

#if REGRESSION_LEVEL_1
	// every encoding of up to 16 bits
	nrOfFailedTestCases += ReportTestResult(VerifyArrays<posit< 8, 2>>(reportTestCases, 1u << 8), "posit< 8,2>", test_tag);
	nrOfFailedTestCases += ReportTestResult(VerifyArrays<posit<16, 1>>(reportTestCases, 1u << 16), "posit<16,1>", test_tag);
	nrOfFailedTestCases += ReportTestResult(VerifyArrays<posit<32, 2>>(reportTestCases, 100000), "posit<32,2>", test_tag);
#endif

#if REGRESSION_LEVEL_2
	nrOfFailedTestCases += ReportTestResult(VerifyArrays<posit<16, 2>>(reportTestCases, 1u << 16), "posit<16,2>", test_tag);
	nrOfFailedTestCases += ReportTestResult(VerifyArrays<posit<16, 0>>(reportTestCases, 1u << 16), "posit<16,0>", test_tag);
#endif

#if REGRESSION_LEVEL_3
	// 16 bits in doubles, and no vector code at all
	nrOfFailedTestCases += ReportTestResult(VerifyArrays<posit<16, 3, std::uint16_t>>(reportTestCases, 1u << 16), "posit<16,3>", test_tag);
	nrOfFailedTestCases += ReportTestResult(VerifyArrays<posit<12, 1>>(reportTestCases, 1u << 12), "posit<12,1>", test_tag);
#endif

#if REGRESSION_LEVEL_4
	nrOfFailedTestCases += ReportTestResult(VerifyArrays<posit<32, 0, std::uint32_t>>(reportTestCases, 100000), "posit<32,0>", test_tag);
	nrOfFailedTestCases += ReportTestResult(VerifyArrays<posit<32, 2>>(reportTestCases, 3000000), "posit<32,2>", test_tag);
#endif

	ReportTestSuiteResults(test_suite, nrOfFailedTestCases);
	return (nrOfFailedTestCases > 0 ? EXIT_FAILURE : EXIT_SUCCESS);
#endif  // MANUAL_TESTING
}
catch (char const* msg) {
	std::cerr << "Caught ad-hoc exception: " << msg << std::endl;
	return EXIT_FAILURE;
}
catch (const sw::universal::universal_arithmetic_exception& err) {
	std::cerr << "Caught unexpected universal arithmetic exception : " << err.what() << std::endl;
	return EXIT_FAILURE;
}
catch (const sw::universal::universal_internal_exception& err) {
	std::cerr << "Caught unexpected universal internal exception: " << err.what() << std::endl;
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
