// native_functions.cpp: test suite runner for the kernels below the posit math library
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
#include <universal/utility/directives.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <universal/number/posit/posit.hpp>
#include <universal/number/posit/batch.hpp>
#include <universal/verification/test_suite.hpp>

// elementary.cpp verifies the functions of posits against efloat. They are right as long as every kernel is within its
// bound, which this file checks against <cmath>: its functions are off by a few 2^-53, and the closest bound is 2^-46.
// Then the functions that take and return the values of posits, and powers that are exact and often lie halfway between
// two posits, where no bound decides.

namespace {

	using namespace sw::universal;
	using posit_functions::function;
	using posit_functions::precision;

	#define FUNCTIONS(F) \
		F(exp) F(exp2) F(exp10) F(expm1) F(log) F(log2) F(log10) F(log1p) F(sin) F(cos) F(tan) F(asin) F(acos) F(atan) \
		F(sinh) F(cosh) F(tanh) F(asinh) F(acosh) F(atanh)

	double exp10(double x) { return std::pow(10.0, x); }

	template<function f>
	double Reference(double x) {
		using namespace std;
		double y = 0.0;
		#define F(name) if constexpr (f == function::name) y = name(x);
		FUNCTIONS(F)
		#undef F
		if constexpr (f == function::exp || f == function::exp2 || f == function::exp10) y = max(y, numeric_limits<double>::min());   // never 0
		if constexpr (f == function::log1p || f == function::atanh) y = isinf(y) ? numeric_limits<double>::quiet_NaN() : y;           // poles
		return y;
	}

	// The kernels of sine, cosine and tangent return NaN for arguments from here on, and leave them to efloat
	template<function f, precision level>
	constexpr double limit = (f == function::sin || f == function::cos || f == function::tan) ?
		posit_functions::scalar::kernels<posit_functions::one_double, level>::limit : std::numeric_limits<double>::infinity();

	// For results beyond maxpos a kernel returns something from there on, and for those below minpos something up to there,
	// but not 0
	class BoundCheck {
	public:
		BoundCheck(const char* fn, double tolerance, double limit, double maxpos, bool report) : fn(fn), tolerance(tolerance), limit(limit), maxpos(maxpos), reportTestCases(report) {}
		void operator()(double x, double y, double want) {
			const double size = std::fabs(want), result = std::fabs(y);
			const bool same_sign = std::signbit(y) == std::signbit(want);
			bool good = std::fabs(y - want) <= tolerance * size;
			if (std::isnan(want)) good = std::isnan(y);
			else if (std::isnan(y)) good = std::fabs(x) >= limit;
			else if (size > maxpos) good = result >= maxpos && same_sign;
			else if (size < 1.0 / maxpos && size > 0.0) good = result <= 1.0 / maxpos && result > 0.0 && same_sign;
			if (good) return;
			if (fails++ < 5 && reportTestCases) std::cerr << "FAIL " << fn << '(' << x << ") = " << y << " want " << want << '\n';
		}
		int failures() const { return fails; }
	private:
		const char* fn;
		double tolerance, limit, maxpos;
		bool reportTestCases;
		int fails = 0;
	};

	// the values of posits, all of them for up to 16 bits, but not zero and NaR
	template<typename Posit>
	std::vector<double> Values(std::size_t nrSamples) {
		std::mt19937_64 rng(1);
		const std::uint64_t encodings = std::uint64_t(1) << Posit::nbits;
		std::vector<double> x;
		for (std::uint64_t i = 0; i < (Posit::nbits <= 16u ? encodings : nrSamples); ++i) {
			Posit p;
			p.setbits(Posit::nbits <= 16u ? i : (i % 2u) ? rng() % encodings : Posit(std::ldexp(double(rng() >> 11), -51) - 2.0).encoding());
			if (!p.iszero() && !p.isnar()) x.push_back(double(p));
		}
		while (x.size() % 8u != 0u) x.push_back(1.0);
		return x;
	}

	template<function f, precision level>
	int VerifyKernel(const char* fn, const std::vector<double>& x, double maxpos, bool reportTestCases) {
		BoundCheck check(fn, posit_functions::tolerance<posit_functions::correct_bits<level>>, limit<f, level>, maxpos, reportTestCases);
		for (double v : x) check(v, posit_functions::approximate<f, level>(v), Reference<f>(v));
		return check.failures();
	}
	// level is the first kernel for this configuration
	template<typename Posit>
	int VerifyKernels(bool reportTestCases, std::size_t nrSamples) {
		constexpr precision level = posit_functions::first<Posit::nbits>;
		const std::vector<double> x = Values<Posit>(nrSamples);
		const double maxpos = double(Posit(SpecificValue::maxpos));
		int fails = 0;
		#define F(name) \
			fails += VerifyKernel<function::name, level>(#name, x, maxpos, reportTestCases); \
			fails += VerifyKernel<function::name, precision::fine>(#name, x, maxpos, reportTestCases);
		FUNCTIONS(F)
		#undef F
		return fails;
	}

#if POSIT_BATCH_AVX2
	// the kernels for arrays, whose vectors hold floats up to 16 bits with es <= 2, and else doubles
	template<function f>
	POSIT_AVX2 void Approximate(const std::vector<double>& x, std::vector<float>& y) {
		for (std::size_t i = 0; i < x.size(); i += 8u) {
			const __m256 v = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(_mm256_loadu_pd(&x[i]))), _mm256_cvtpd_ps(_mm256_loadu_pd(&x[i + 4u])), 1);
			_mm256_storeu_ps(&y[i], posit_functions::vector::kernels<posit_functions::eight_floats, precision::single>::template of<f>(v));
		}
	}
	template<function f, precision level>
	POSIT_AVX2 void Approximate(const std::vector<double>& x, std::vector<double>& y) {
		for (std::size_t i = 0; i < x.size(); i += 4u) {
			_mm256_storeu_pd(&y[i], posit_functions::vector::kernels<posit_functions::four_doubles, level>::template of<f>(_mm256_loadu_pd(&x[i])));
		}
	}
	template<typename Posit>
	int VerifyArrayKernels(bool reportTestCases, std::size_t nrSamples) {
		if (!posit_batch::available()) return 0;
		constexpr bool floats = posit_batch::functions::in_floats<Posit::nbits, Posit::es>;
		constexpr precision level = floats ? precision::single : posit_functions::first<Posit::nbits>;
		const std::vector<double> x = Values<Posit>(nrSamples);
		const double maxpos = double(Posit(SpecificValue::maxpos));
		std::vector<std::conditional_t<floats, float, double>> y(x.size());
		int fails = 0;
		#define F(name) { \
			if constexpr (floats) Approximate<function::name>(x, y); else Approximate<function::name, level>(x, y); \
			BoundCheck check(#name, posit_batch::functions::tolerance<function::name, level>, limit<function::name, level>, maxpos, reportTestCases); \
			for (std::size_t i = 0; i < x.size(); ++i) check(x[i], double(y[i]), Reference<function::name>(x[i])); \
			fails += check.failures(); }
		FUNCTIONS(F)
		#undef F
		return fails;
	}
#else
	template<typename Posit>
	int VerifyArrayKernels(bool, std::size_t) { return 0; }
#endif

	template<typename Posit>
	bool SameValue(double value, const Posit& p) { return p.isnar() ? std::isnan(value) : value == double(p); }

	// the functions from values to values against those of posits
	template<typename Posit>
	int VerifyValues(bool reportTestCases, std::size_t nrSamples) {
		namespace pf = posit_functions;
		std::mt19937_64 rng(2);
		const std::uint64_t encodings = std::uint64_t(1) << Posit::nbits;
		int fails = 0;
		auto check = [&](const char* fn, const Posit& x, double got, const Posit& want) {
			if (SameValue(got, want)) return;
			if (fails++ < 5 && reportTestCases) std::cerr << "FAIL value of " << fn << '(' << to_binary(x) << ") = " << got << " want " << want << '\n';
		};
		const std::size_t n = (Posit::nbits <= 12u) ? std::size_t(encodings) : nrSamples;
		for (std::size_t i = 0; i < n; ++i) {
			Posit x, y;
			x.setbits(Posit::nbits <= 12u ? i : (i == 0u) ? encodings / 2u : rng() % encodings);
			y.setbits(rng() % encodings);
			if (i % 4u == 1u) x = Posit(std::ldexp(double(rng() >> 11), -50) - 4.0);
			if (i % 4u >= 2u) y = Posit(double(int(rng() % 17u) - 8) * 0.5);
			const double a = x.isnar() ? std::nan("") : double(x), b = y.isnar() ? std::nan("") : double(y);
			#define F(f) check(#f, x, pf::evaluate_values<pf::function::f, Posit>([](Posit u) { return Posit(f(u)); }, a), f(x));
			FUNCTIONS(F)
			#undef F
			check("atan2", x, pf::evaluate_values<pf::function::atan2, Posit>([](Posit u, Posit v) { return atan2(u, v); }, a, b), atan2(x, y));
			check("hypot", x, pf::evaluate_values<pf::function::hypot, Posit>([](Posit u, Posit v) { return hypot(u, v); }, a, b), hypot(x, y));
			check("pow", x, pf::power_values<Posit>([](Posit u, double v) { return pow(u, v); }, a, b), pow(x, y));
			check("pow(x, int)", x, pf::power_values<Posit>([](Posit u, int v) { return pow(u, v); }, a, int(i % 41u) - 20), pow(x, int(i % 41u) - 20));
			check("floor", x, pf::to_integer<pf::direction::floor>(a), floor(x));
			check("ceil", x, pf::to_integer<pf::direction::ceil>(a), ceil(x));
			check("trunc", x, pf::to_integer<pf::direction::trunc>(a), trunc(x));
			check("round", x, pf::to_integer<pf::direction::round>(a), round(x));
			check("fmod", x, pf::remainder_values<false, Posit>([](Posit u, Posit v) { return fmod(u, v); }, a, b), fmod(x, y));
			check("remainder", x, pf::remainder_values<true, Posit>([](Posit u, Posit v) { return remainder(u, v); }, a, b), remainder(x, y));
		}
		return fails;
	}

	// (k / 2^s)^(n / 2) for squares and powers with n = 2, 3, 4, 5: a double holds the result, which often is a tie
	template<typename Posit>
	int VerifyExactPowers(bool reportTestCases) {
		int fails = 0;
		for (int k = 1; k < (1 << 10); ++k) {
			for (int scale = -6; scale <= 6; ++scale) {
				const double root = std::ldexp(double(k), scale - 5), square = root * root;
				const Posit x(square);
				if (double(x) != square) continue;
				double power = square;                 // root^n
				for (int n = 2; n <= 5; ++n, power *= root) {
					const Posit want(power), got[] = { pow(x, Posit(0.5 * n)), pow(x, 0.5 * n) };
					for (const Posit& p : got) {
						if (p == want) continue;
						if (fails++ < 5 && reportTestCases) std::cerr << "FAIL pow(" << x << ", " << 0.5 * n << ") = " << p << " want " << want << '\n';
					}
					if (n % 2 == 0 && pow(x, n / 2) != want) ++fails;
				}
			}
		}
		return fails;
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
	std::string test_suite  = "posit functions from native arithmetic";
	bool reportTestCases    = true;
	int nrOfFailedTestCases = 0;

	ReportTestSuiteHeader(test_suite, reportTestCases);

#if MANUAL_TESTING

	nrOfFailedTestCases += ReportTestResult(VerifyKernels<posit<16, 1>>(true, 0), "posit<16,1>", "bounds of the kernels");

	ReportTestSuiteResults(test_suite, nrOfFailedTestCases);
	return EXIT_SUCCESS;   // ignore failures
#else

#if REGRESSION_LEVEL_1
	nrOfFailedTestCases += ReportTestResult(VerifyKernels<posit<16, 1>>(reportTestCases, 0), "posit<16,1>", "bounds of the kernels");
	nrOfFailedTestCases += ReportTestResult(VerifyKernels<posit<32, 2>>(reportTestCases, 100000), "posit<32,2>", "bounds of the kernels");
	nrOfFailedTestCases += ReportTestResult(VerifyArrayKernels<posit<16, 1>>(reportTestCases, 0), "posit<16,1>", "bounds of the kernels for arrays");
	nrOfFailedTestCases += ReportTestResult(VerifyArrayKernels<posit<32, 2>>(reportTestCases, 100000), "posit<32,2>", "bounds of the kernels for arrays");
	nrOfFailedTestCases += ReportTestResult(VerifyValues<posit< 8, 2>>(reportTestCases, 0), "posit< 8,2>", "functions of values");
	nrOfFailedTestCases += ReportTestResult(VerifyValues<posit<16, 1>>(reportTestCases, 10000), "posit<16,1>", "functions of values");
	nrOfFailedTestCases += ReportTestResult(VerifyValues<posit<32, 2>>(reportTestCases, 10000), "posit<32,2>", "functions of values");
	nrOfFailedTestCases += ReportTestResult(VerifyExactPowers<posit< 8, 2>>(reportTestCases), "posit< 8,2>", "exact powers");
	nrOfFailedTestCases += ReportTestResult(VerifyExactPowers<posit<16, 1>>(reportTestCases), "posit<16,1>", "exact powers");
	nrOfFailedTestCases += ReportTestResult(VerifyExactPowers<posit<32, 2>>(reportTestCases), "posit<32,2>", "exact powers");
#endif

#if REGRESSION_LEVEL_2
	nrOfFailedTestCases += ReportTestResult(VerifyKernels<posit<16, 2>>(reportTestCases, 0), "posit<16,2>", "bounds of the kernels");
	nrOfFailedTestCases += ReportTestResult(VerifyArrayKernels<posit<16, 2>>(reportTestCases, 0), "posit<16,2>", "bounds of the kernels for arrays");
	nrOfFailedTestCases += ReportTestResult(VerifyArrayKernels<posit<16, 0>>(reportTestCases, 0), "posit<16,0>", "bounds of the kernels for arrays");
	nrOfFailedTestCases += ReportTestResult(VerifyValues<posit<11, 1>>(reportTestCases, 0), "posit<11,1>", "functions of values");
	nrOfFailedTestCases += ReportTestResult(VerifyValues<posit<20, 0>>(reportTestCases, 10000), "posit<20,0>", "functions of values");
#endif

#if REGRESSION_LEVEL_3
	nrOfFailedTestCases += ReportTestResult(VerifyKernels<posit<16, 3>>(reportTestCases, 0), "posit<16,3>", "bounds of the kernels");
	nrOfFailedTestCases += ReportTestResult(VerifyArrayKernels<posit<16, 3>>(reportTestCases, 0), "posit<16,3>", "bounds of the kernels for arrays");
	nrOfFailedTestCases += ReportTestResult(VerifyKernels<posit<32, 3>>(reportTestCases, 1000000), "posit<32,3>", "bounds of the kernels");
#endif

#if REGRESSION_LEVEL_4
	nrOfFailedTestCases += ReportTestResult(VerifyKernels<posit<32, 2>>(reportTestCases, 10000000), "posit<32,2>", "bounds of the kernels");
	nrOfFailedTestCases += ReportTestResult(VerifyArrayKernels<posit<32, 2>>(reportTestCases, 10000000), "posit<32,2>", "bounds of the kernels for arrays");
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
