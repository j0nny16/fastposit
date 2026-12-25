// batch_transform.cpp: test suite runner for formulas on arrays of posits
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
#include <universal/utility/directives.hpp>
// the reference are single posits: a NaR has to come out as a NaR, not as an exception
#define POSIT_THROW_ARITHMETIC_EXCEPTION 0
#include <universal/number/posit/posit.hpp>
#include <universal/number/posit/batch.hpp>
#include <universal/verification/test_suite.hpp>
#include <cmath>
#include <cstdint>
#include <random>
#include <tuple>
#include <vector>

namespace {

	using namespace sw::universal;

	/// 0, NaR, 1 and the ends of the range, with both signs and with their neighbors
	template<typename Posit>
	std::vector<Posit> SpecialValues() {
		std::vector<Posit> x;
		for (std::uint64_t around : { std::uint64_t(0), std::uint64_t(1) << (Posit::nbits - 2), std::uint64_t(1) << (Posit::nbits - 1) }) {
			for (std::uint64_t i = 0; i < 9; ++i) {
				Posit p;
				p.setbits((around + i - 4) & (~0ull >> (64 - Posit::nbits)));
				x.push_back(p);
				x.push_back(-p);
			}
		}
		return x;
	}

	/// all pairs of 8 bits, or all pairs of special values and then random ones: numbers around 1, simple ones whose
	/// sums and products are often ties, and any encodings
	template<typename Posit>
	void Operands(std::size_t nrOfRandoms, std::vector<Posit>& a, std::vector<Posit>& b) {
		if constexpr (Posit::nbits == 8) {
			for (unsigned i = 0; i < 65536; ++i) {
				Posit x, y;
				x.setbits(i >> 8); y.setbits(i & 255);
				a.push_back(x); b.push_back(y);
			}
		}
		else {
			for (const Posit& x : SpecialValues<Posit>()) for (const Posit& y : SpecialValues<Posit>()) { a.push_back(x); b.push_back(y); }
			std::mt19937_64 generator(1);
			std::normal_distribution<double> normal(0.0, 1.0);
			const auto random = [&]() {
				Posit p;
				switch (generator() % 4) {
				case 0: p.setbits(generator() & (~0ull >> (64 - Posit::nbits))); break;
				case 1: p = 1.0 + 0.125 * double(generator() % 8); break;
				default: p = normal(generator); break;
				}
				return p;
			};
			for (std::size_t i = 0; i < nrOfRandoms; ++i) { a.push_back(random()); b.push_back(random()); }
		}
	}

	template<typename Posit>
	int Compare(const char* formula, std::size_t n, const Posit* result, const Posit* reference, bool reportTestCases) {
		int nrOfFailedTests = 0;
		for (std::size_t i = 0; i < n; ++i) {
			if (result[i] == reference[i]) continue;
			++nrOfFailedTests;
			if (reportTestCases) std::cerr << "FAIL " << formula << " element " << i << ": " << to_binary(result[i]) << " instead of " << to_binary(reference[i]) << '\n';
		}
		return nrOfFailedTests;
	}

	/// every operator and function in a formula of its own
	template<typename Posit>
	int VerifyOperators(bool reportTestCases, const std::vector<Posit>& a, const std::vector<Posit>& b, const Posit& s, const Posit& t) {
		const std::size_t n = a.size();
		std::vector<Posit> c(b.rbegin(), b.rend()), r(n), reference(n);
		int nrOfFailedTests = 0;
		const auto check = [&](const char* formula, auto f) {
			posit_batch::transform(n, f, r.data(), a.data(), b.data(), c.data());
			for (std::size_t i = 0; i < n; ++i) reference[i] = f(a[i], b[i], c[i]);
			nrOfFailedTests += Compare(formula, n, r.data(), reference.data(), reportTestCases);
		};
		#define CHECK_FORMULA(...) check(#__VA_ARGS__, [=](const auto& x, [[maybe_unused]] const auto& y, [[maybe_unused]] const auto& z) { return __VA_ARGS__; })
		CHECK_FORMULA(x);
		CHECK_FORMULA(-x);
		CHECK_FORMULA(abs(x));
		CHECK_FORMULA(sqrt(x));
		CHECK_FORMULA(x + y);
		CHECK_FORMULA(x - y);
		CHECK_FORMULA(x * y);
		CHECK_FORMULA(x / y);
		CHECK_FORMULA(min(x, y));
		CHECK_FORMULA(max(x, y));
		CHECK_FORMULA(fma(x, y, z));
		CHECK_FORMULA(fmma(x, y, z, x));
		// one value for all elements, in every place
		CHECK_FORMULA(x + s);
		CHECK_FORMULA(s + x);
		CHECK_FORMULA(x - s);
		CHECK_FORMULA(s - x);
		CHECK_FORMULA(x * s);
		CHECK_FORMULA(s * x);
		CHECK_FORMULA(x / s);
		CHECK_FORMULA(s / x);
		CHECK_FORMULA(min(x, s));
		CHECK_FORMULA(max(s, x));
		CHECK_FORMULA(fma(x, s, y));
		CHECK_FORMULA(fma(s, t, x));
		CHECK_FORMULA(fmma(x, s, y, t));
		CHECK_FORMULA(fmma(s, x, t, s));
		// a quotient that is NaR stays one, whatever follows
		CHECK_FORMULA(s / (x / y));
		CHECK_FORMULA(min(x / y, z));
		CHECK_FORMULA(max(z, x / y));
		#undef CHECK_FORMULA
		return nrOfFailedTests;
	}

	/// The constants of the Adam optimizer. Two results take the place of operands, and are operands themselves
	template<typename Posit>
	struct Adam {
		Posit beta1{ 0.875 }, beta2{ 0.96875 }, rest1{ Posit(1) - beta1 }, rest2{ Posit(1) - beta2 };
		Posit scale1{ Posit(1) / rest1 }, scale2{ Posit(1) / rest2 }, rate{ 0.0078125 }, epsilon{ 1.0e-8 };

		template<typename X>
		auto operator()(const X& weight, X mean, X variance, const X& gradient) const {
			mean = fmma(mean, beta1, gradient, rest1);
			variance = fmma(variance, beta2, gradient * gradient, rest2);
			return std::tuple(weight - ((mean * scale1) * rate) / (sqrt(variance * scale2) + epsilon), mean, variance);
		}
	};

	/// formulas of several operations, whose results are operands of others: they must have the value of the rounded posit
	template<typename Posit>
	int VerifyChains(bool reportTestCases, const std::vector<Posit>& a, const std::vector<Posit>& b) {
		const std::size_t n = a.size();
		const Posit mean(0.1), scale(3.1), shift(-0.7);
		std::vector<Posit> r(n), reference(n);
		int nrOfFailedTests = 0;

		const auto scaled = [=](const auto& x) { return (x - mean) * scale + shift; };
		posit_batch::transform(n, scaled, r.data(), a.data());
		for (std::size_t i = 0; i < n; ++i) reference[i] = scaled(a[i]);
		nrOfFailedTests += Compare("(x - mean) * scale + shift", n, r.data(), reference.data(), reportTestCases);

		// with results beyond maxpos, below minpos, NaR and zero on the way
		const auto assignments = [=](auto x, const auto& y) {
			x *= y; x *= y; x += y; x /= y; x -= scale; x *= x; x *= x; x /= scale; x += mean; x *= shift; x -= y;
			return x;
		};
		posit_batch::transform(n, assignments, r.data(), a.data(), b.data());
		for (std::size_t i = 0; i < n; ++i) reference[i] = assignments(a[i], b[i]);
		nrOfFailedTests += Compare("assignments", n, r.data(), reference.data(), reportTestCases);

		const Adam<Posit> adam;
		std::vector<Posit> w = a, m(n), v(n), w1(n), m1(n), v1(n);
		for (std::size_t i = 0; i < n; ++i) { m[i] = b[n - 1 - i]; v[i] = abs(a[n - 1 - i]); std::tie(w1[i], m1[i], v1[i]) = adam(w[i], m[i], v[i], b[i]); }
		posit_batch::transform(n, adam, std::tuple(w.data(), m.data(), v.data()), w.data(), m.data(), v.data(), b.data());
		nrOfFailedTests += Compare("Adam, weight", n, w.data(), w1.data(), reportTestCases);
		nrOfFailedTests += Compare("Adam, mean", n, m.data(), m1.data(), reportTestCases);
		nrOfFailedTests += Compare("Adam, variance", n, v.data(), v1.data(), reportTestCases);

		// arrays of any length, and what follows them
		const Posit guard(3);
		for (std::size_t length = 0; length < 1100; length += (length < 70 ? 1 : 29)) {
			r[length] = guard;
			posit_batch::transform(length, assignments, r.data(), a.data() + 1, b.data() + 2);
			for (std::size_t i = 0; i < length; ++i) reference[i] = assignments(a[i + 1], b[i + 2]);
			reference[length] = guard;
			nrOfFailedTests += Compare("length", length + 1, r.data(), reference.data(), reportTestCases);
		}
		return nrOfFailedTests;
	}

	/// Results next to a tie between two posits, much closer than the native numbers can tell that compute them. Random
	/// operands of 32 bits have no such results. In formulas and in the operations on arrays
	template<typename Posit>
	int VerifyNearTies(bool reportTestCases, std::size_t n) {
		constexpr int digits = int(Posit::nbits) - 2 - int(Posit::es);                   // of a posit between 1/2 and 2
		constexpr std::uint64_t one = std::uint64_t(1) << digits, half = one / 2;
		std::mt19937_64 generator(2);
		const auto below = [&](std::uint64_t limit) { return std::uint64_t(generator() % limit); };
		const auto odd = [&]() { return (half + below(half)) | 1u; };                     // with all digits
		const auto little = [&]() { return 2 * below(8) - 7; };                          // -7, -5, ... 7
		const auto number = [](std::uint64_t integer, int scale) { return Posit(std::ldexp(double(integer), scale)); };
		const auto inverse = [](std::uint64_t odd) {                                     // modulo 2^64
			std::uint64_t x = odd;
			for (int i = 0; i < 5; ++i) x *= 2 - odd * x;
			return x;
		};

		std::vector<Posit> a(n), b(n), c(n), d(n, Posit(1)), r(n), reference(n);
		// One kind after the other: a doubtful element would take its neighbors along on the careful way, and hide their errors
		const std::size_t kinds = Posit::nbits > 8 ? 5 : 4;
		for (std::size_t i = 0; i < n; ++i) {
			std::uint64_t x, y, z, w, rest;
			switch (i * kinds / n) {
			case 0:       // a / b = t / 2^(digits+1) and a tiny rest, for an odd t with one digit more than a posit
				do {
					const std::uint64_t t = (one + below(one)) | 1u;
					rest = little();
					y = rest * inverse(t) % (2 * one);
					x = (t * y - rest) / (2 * one);
				} while (y < half || y >= one);
				a[i] = number(x, 1 - digits); b[i] = number(y, 1 - digits);
				break;
			case 1:       // a b ends in half a unit of a posit and a tiny rest, and c is a number of units
				do {
					x = odd();
					y = (half + little()) * inverse(x) % one;
				} while (x * y < half * one);
				a[i] = number(x, -digits); b[i] = number(y, -digits); c[i] = number(below(half / 2), -digits);
				break;
			case 2:       // a b is a tie, and c is tiny
				a[i] = number((half + below(half / 4)) | 1u, 1 - digits); b[i] = Posit(1.5);
				c[i] = number(odd(), -2 * digits - int(below(2 * digits)));
				break;
			case 3:       // a b is half a unit of c, and a little more
				a[i] = number(1, -digits); b[i] = number(half + below(8), 1 - digits); c[i] = number(odd(), 1 - digits);
				break;
			default: {    // a b and c d have twice the digits of a posit. They cancel, and what is left, about 2^e, is next to a tie
				const int e = -4 - int(below(6)), k = e >> Posit::es;
				const std::uint64_t unit = one >> (k - e);                               // of posits of that size, where 1 is the last digit of a b
				do {
					x = odd(); y = odd(); z = odd();
					w = (x * y - unit * below(one / unit) - unit / 2 - little()) * inverse(z) % one;
				} while (w < half || (x * y - z * w) >> (2 * digits + e) != 1u);
				a[i] = number(x, -digits); b[i] = number(y, -digits); c[i] = -number(z, -digits); d[i] = number(w, -digits);
				break;
			}
			}
			if (below(2)) { a[i] = -a[i]; c[i] = -c[i]; }
			if (below(2)) { b[i] = -b[i]; d[i] = -d[i]; }
		}

		int nrOfFailedTests = 0;
		const auto check = [&](const char* formula, auto f, auto on_arrays) {
			for (std::size_t i = 0; i < n; ++i) reference[i] = f(a[i], b[i], c[i], d[i]);
			posit_batch::transform(n, f, r.data(), a.data(), b.data(), c.data(), d.data());
			nrOfFailedTests += Compare(formula, n, r.data(), reference.data(), reportTestCases);
			on_arrays();
			nrOfFailedTests += Compare(formula, n, r.data(), reference.data(), reportTestCases);
		};
		const Posit s(1.5), t(1);
		check("x / y", [](const auto& x, const auto& y, const auto&, const auto&) { return x / y; }, [&] { posit_batch::div(n, a.data(), b.data(), r.data()); });
		check("x * y", [](const auto& x, const auto& y, const auto&, const auto&) { return x * y; }, [&] { posit_batch::mul(n, a.data(), b.data(), r.data()); });
		check("fma(x, y, z)", [](const auto& x, const auto& y, const auto& z, const auto&) { return fma(x, y, z); },
			[&] { posit_batch::fma(n, a.data(), b.data(), c.data(), r.data()); });
		check("fmma(x, s, z, t)", [=](const auto& x, const auto&, const auto& z, const auto&) { return fmma(x, s, z, t); },
			[&] { posit_batch::fmma(n, a.data(), s, c.data(), t, r.data()); });
		check("fmma(z, t, x, s)", [=](const auto& x, const auto&, const auto& z, const auto&) { return fmma(z, t, x, s); },
			[&] { posit_batch::fmma(n, c.data(), t, a.data(), s, r.data()); });
		check("fmma(x, y, z, w)", [](const auto& x, const auto& y, const auto& z, const auto& w) { return fmma(x, y, z, w); }, [] {});
		check("fmma(z, w, x, y)", [](const auto& x, const auto& y, const auto& z, const auto& w) { return fmma(z, w, x, y); }, [] {});
		return nrOfFailedTests;
	}

	template<typename Posit>
	int VerifyTransform(bool reportTestCases, std::size_t nrOfRandoms) {
		int nrOfFailedTestCases = 0;
		const std::string tag = type_tag(Posit());
		std::vector<Posit> a, b;
		Operands(nrOfRandoms, a, b);
		nrOfFailedTestCases += ReportTestResult(VerifyOperators(reportTestCases, a, b, Posit(0.3), Posit(-7)), tag, "operators");
		nrOfFailedTestCases += ReportTestResult(VerifyOperators(reportTestCases, a, b, Posit(SpecificValue::maxpos), Posit(SpecificValue::minneg)), tag, "large and small values");
		nrOfFailedTestCases += ReportTestResult(VerifyChains(reportTestCases, a, b), tag, "chains of operations");
		nrOfFailedTestCases += ReportTestResult(VerifyNearTies<Posit>(reportTestCases, 20000), tag, "next to a tie");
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
	std::string test_suite  = "posit formulas on arrays validation";
	bool reportTestCases    = false;
	int nrOfFailedTestCases = 0;

	ReportTestSuiteHeader(test_suite, reportTestCases);

#if MANUAL_TESTING
	nrOfFailedTestCases += VerifyTransform<posit<16, 1>>(true, 10000);
	ReportTestSuiteResults(test_suite, nrOfFailedTestCases);
	return EXIT_SUCCESS;
#else

#if REGRESSION_LEVEL_1
	nrOfFailedTestCases += VerifyTransform<posit< 8, 0>>(reportTestCases, 0);
	nrOfFailedTestCases += VerifyTransform<posit< 8, 2>>(reportTestCases, 0);
	nrOfFailedTestCases += VerifyTransform<posit<16, 1>>(reportTestCases, 100000);
	nrOfFailedTestCases += VerifyTransform<posit<16, 2>>(reportTestCases, 100000);
	nrOfFailedTestCases += VerifyTransform<posit<32, 2>>(reportTestCases, 100000);
#endif

#if REGRESSION_LEVEL_2
	nrOfFailedTestCases += VerifyTransform<posit< 8, 1>>(reportTestCases, 0);
	nrOfFailedTestCases += VerifyTransform<posit<16, 0>>(reportTestCases, 100000);
	nrOfFailedTestCases += VerifyTransform<posit<16, 3, std::uint16_t>>(reportTestCases, 100000);
	nrOfFailedTestCases += VerifyTransform<posit<32, 0>>(reportTestCases, 100000);
	nrOfFailedTestCases += VerifyTransform<posit<32, 3, std::uint32_t>>(reportTestCases, 100000);
#endif

#if REGRESSION_LEVEL_3
	// without vector code: the formula gets single posits
	nrOfFailedTestCases += VerifyTransform<posit<12, 1>>(reportTestCases, 100000);
#endif

#if REGRESSION_LEVEL_4
	nrOfFailedTestCases += VerifyTransform<posit<16, 1>>(reportTestCases, 3000000);
	nrOfFailedTestCases += VerifyTransform<posit<16, 2>>(reportTestCases, 3000000);
	nrOfFailedTestCases += VerifyTransform<posit<32, 2>>(reportTestCases, 3000000);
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
