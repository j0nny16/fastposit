// batch_approximate.cpp: test suite runner for the loops over arrays of posits that round less often than posit arithmetic
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// These functions are allowed to be wrong, but not by more than their comments say, and in the same way everywhere.
// The tests compare them with
//   the exact result: it may be off by the documented bound, and differ from the correctly rounded one as often as documented
//   the code for one element at a time, bit for bit: what a processor without AVX2 computes
//   themselves, with the work split as threads would split it
#include <universal/utility/directives.hpp>
// a NaR has to come out as a NaR, not as an exception
#define POSIT_THROW_ARITHMETIC_EXCEPTION 0
#include <universal/number/posit/posit.hpp>
#include <universal/number/posit/batch/approximate.hpp>
#include <universal/verification/test_suite.hpp>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace {

	using namespace sw::universal;

	/// posits of every kind: any encoding, values around 1, zeros and NaR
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
	std::vector<Posit> Normal(std::size_t n, unsigned seed, double deviation) {
		std::mt19937_64 generator(seed);
		std::normal_distribution<double> normal(0.0, deviation);
		std::vector<Posit> x(n);
		for (Posit& p : x) p = normal(generator);
		return x;
	}

	/// how many posits a is away from b
	template<typename Posit>
	std::int64_t Units(const Posit& a, const Posit& b) {
		const auto code = [](const Posit& p) { return std::int64_t(std::uint64_t(p.encoding()) << (64 - Posit::nbits)) >> (64 - Posit::nbits); };
		return std::abs(code(a) - code(b));
	}

	/// whether result is the posit nearest to a number that is off value by error at most
	template<typename Posit>
	bool Within(const Posit& result, double value, double error) {
		const double infinity = std::numeric_limits<double>::infinity();
		return Posit(std::nextafter(value - error, -infinity)) <= result && result <= Posit(std::nextafter(value + error, infinity));
	}

	/// a sum of products in two doubles, far more precise than what it is compared with
	struct Reference {
		double hi = 0.0, lo = 0.0, size = 0.0;
		void add(double x) {
			const double t = hi + x, z = t - hi;
			lo += (hi - (t - z)) + (x - z);
			hi = t;
		}
		void add(double a, double b) {
			const double p = a * b;
			add(p);
			lo += std::fma(a, b, -p);
			size += std::fabs(p);
		}
		double value() const { return hi + lo; }
	};

	template<typename Posit>
	bool Same(const std::vector<Posit>& a, const std::vector<Posit>& b) { return a == b; }

	/// products of matrices of any shape and any kind of number
	template<typename Posit>
	int VerifyMatmul(bool reportTestCases, unsigned nrOfRounds) {
		using View = posit_batch::matrix_view<Posit>;
		std::mt19937_64 generator(5);
		int nrOfFailedTests = 0;
		for (unsigned round = 0; round < nrOfRounds; ++round) {
			const std::size_t rows = 1 + generator() % (round % 10 == 0 ? 210 : 14), columns = 1 + generator() % 40, K = generator() % (round % 8 == 0 ? 600 : 40);
			const bool withNaR = round % 5 == 0, turned_a = round % 3 == 1, turned_b = round % 4 == 1;
			std::vector<Posit> a = Operands<Posit>(rows * K + 1, round, withNaR), b = Operands<Posit>(K * columns + 1, round + 1000, withNaR);
			const std::vector<Posit> addend = Operands<Posit>(columns, round + 2000, withNaR);
			const Posit* const c = round % 2 == 0 ? addend.data() : nullptr;
			const View A{ a.data(), std::ptrdiff_t(turned_a ? 1 : K), std::ptrdiff_t(turned_a ? rows : 1) }, B{ b.data(), std::ptrdiff_t(turned_b ? 1 : columns), std::ptrdiff_t(turned_b ? K : 1) };
			if (K > 2 && round % 3 == 0) {                                       // sums that cancel
				for (std::size_t i = 0; i < rows; ++i) const_cast<Posit&>(A(i, 1)) = -A(i, 0);
				for (std::size_t j = 0; j < columns; ++j) const_cast<Posit&>(B(1, j)) = B(0, j);
			}
			const std::size_t step = columns + round % 3;
			const Posit guard(3);
			std::vector<Posit> r(rows * step, guard), exact(rows * step, guard);
			posit_approximate::matmul(rows, columns, K, A, B, c, r.data(), step);
			posit_batch::matmul(rows, columns, K, A, B, c, exact.data(), step);
			if constexpr (!posit_approximate::adds_floats<Posit>) nrOfFailedTests += !Same(r, exact);
			else {
				std::vector<Posit> single(rows * step, guard), split(rows * step, guard);
				posit_approximate::matmul_single(rows, columns, K, A, B, c, single.data(), step);
				nrOfFailedTests += !Same(r, single);
				// four threads
				const std::size_t top = generator() % (rows + 1), left = generator() % (columns + 1);
				for (int part = 0; part < 4; ++part) {
					const std::size_t i0 = part < 2 ? 0 : top, i1 = part < 2 ? top : rows, j0 = part % 2 == 0 ? 0 : left, j1 = part % 2 == 0 ? left : columns;
					posit_approximate::matmul(i1 - i0, j1 - j0, K, View{ a.data() + std::ptrdiff_t(i0) * A.row_step, A.row_step, A.column_step }, View{ b.data() + std::ptrdiff_t(j0) * B.column_step, B.row_step, B.column_step },
					                          c != nullptr ? c + j0 : nullptr, split.data() + i0 * step + j0, step);
				}
				nrOfFailedTests += !Same(r, split);
				for (std::size_t i = 0; i < rows; ++i) {
					for (std::size_t j = columns; j < step; ++j) nrOfFailedTests += !(r[i * step + j] == guard);
					for (std::size_t j = 0; j < columns; ++j) {
						const Posit& result = r[i * step + j];
						bool nar = c != nullptr && c[j].isnar();
						Reference sum;
						if (c != nullptr) sum.add(double(c[j]), 1.0);
						for (std::size_t k = 0; k < K; ++k) { nar = nar || A(i, k).isnar() || B(k, j).isnar(); sum.add(double(A(i, k)), double(B(k, j))); }
						if (nar ? result == exact[i * step + j] : Within(result, sum.value(), 1.001 * posit_approximate::matmul_error(K) * sum.size)) continue;
						++nrOfFailedTests;
						if (reportTestCases) std::cerr << "FAIL entry " << i << ", " << j << " of round " << round << ": " << to_binary(result) << ", exact " << to_binary(exact[i * step + j]) << '\n';
					}
				}
			}
		}
		return nrOfFailedTests;
	}

	/// how often the results of matmul() differ from the exact ones, on the data the documentation speaks of
	template<typename Posit>
	int VerifyShare(bool reportTestCases, double most) {
		constexpr std::size_t n = 128, K = 400;
		std::size_t differ = 0;
		for (unsigned round = 0; round < 2; ++round) {
			const std::vector<Posit> a = Normal<Posit>(n * K, 2 * round, 0.5), b = Normal<Posit>(K * n, 2 * round + 1, 0.5);
			std::vector<Posit> r(n * n), exact(n * n);
			posit_approximate::matmul(n, n, K, a.data(), b.data(), r.data());
			posit_batch::matmul(n, n, K, a.data(), b.data(), exact.data());
			for (std::size_t i = 0; i < n * n; ++i) differ += !(r[i] == exact[i]);
		}
		const double share = double(differ) / double(2 * n * n);
		if (reportTestCases) std::cerr << type_tag(Posit()) << ": " << 100.0 * share << " percent of the entries differ\n";
		return share > most;
	}

	/// posits as native numbers, which is exact, and native numbers as posits, which is one rounding
	template<typename Posit, typename Real>
	int VerifyConversions(bool reportTestCases) {
		using Bits = std::conditional_t<sizeof(Real) == 4, std::uint32_t, std::uint64_t>;
		const auto copy = [](auto& y, const auto& x) { y = x; };
		std::mt19937_64 generator(3);
		int nrOfFailedTests = 0;
		// all encodings, or random ones, those with few ones and with few zeros
		std::vector<Posit> p(std::size_t(1) << (Posit::nbits < 16 ? Posit::nbits : 16));
		for (std::size_t i = 0; i < p.size(); ++i) p[i].setbits(Posit::nbits <= 16 ? i : i % 4 == 0 ? generator() & 0xFFFFFFFF : i % 4 == 1 ? (generator() & 0xFFFFFFFF) >> generator() % 32 : i % 4 == 2 ? i : 0xFFFFFFFF - i);
		if (Posit::nbits > 16) p[7].setnar();
		std::vector<Real> x(p.size());
		std::vector<Posit> r(p.size());
		posit_approximate::transform<Real>(p.size(), copy, x.data(), std::as_const(p).data());
		posit_approximate::transform<Real>(p.size(), copy, r.data(), std::as_const(p).data());
		for (std::size_t i = 0; i < p.size(); ++i) {
			nrOfFailedTests += !(p[i].isnar() ? std::isnan(x[i]) : x[i] == Real(p[i]) && !(x[i] == 0 && std::signbit(x[i]))) + !(r[i] == p[i]);
		}
		// numbers of any bits, and those halfway between two posits, with their neighbors
		const std::size_t n = 100000;
		std::vector<Real> y(n);
		for (std::size_t i = 0; i < n; ++i) {
			const Posit& q = p[generator() % p.size()];
			Posit above(q);
			++above;
			const Real middle = Real(0.5 * (double(q) + double(above)));
			switch (i % 6) {
			case 0: y[i] = std::bit_cast<Real>(Bits(generator())); break;
			case 1: y[i] = middle; break;
			case 2: y[i] = std::nextafter(middle, Real(1e30)); break;
			case 3: y[i] = std::nextafter(middle, Real(-1e30)); break;
			case 4: y[i] = std::ldexp(Real(i % 5 == 0 ? -1 : 1), int(generator() % 300) - 150); break;   // zero and infinity as well
			default: y[i] = Real(q) * Real(double(generator()) / 0x1p64); break;
			}
		}
		r.assign(n, Posit(0));
		std::vector<Posit> single(n);
		posit_approximate::transform<Real>(n, copy, r.data(), std::as_const(y).data());
		posit_approximate::transform_single<Real>(n, copy, single.data(), std::as_const(y).data());
		for (std::size_t i = 0; i < n; ++i) {
			const double value = std::fabs(double(y[i]));
			Posit nearest(0);
			if (!std::isfinite(value)) nearest.setnar();
			else if (value >= double(std::numeric_limits<Real>::min())) nearest = y[i];
			if (r[i] == nearest && single[i] == nearest) continue;
			++nrOfFailedTests;
			if (reportTestCases) std::cerr << "FAIL " << type_tag(Posit()) << " of " << std::hexfloat << y[i] << std::defaultfloat << ": " << to_binary(r[i]) << " and " << to_binary(single[i]) << ", not " << to_binary(nearest) << '\n';
		}
		return nrOfFailedTests;
	}

	/// formulas over arrays against the same for one element at a time, and against their exact value
	template<typename Posit>
	int VerifyTransform(bool reportTestCases, std::size_t nrOfRandoms) {
		using Real = posit_approximate::native_for<Posit>;
		int nrOfFailedTests = 0;
		const auto everything = [scale = Posit(0.75)](auto& x, auto& y, const auto& z) {
			const auto t = x * scale - z / (abs(y) + 1);
			x = fma(t, z, -y) + min(x, max(y, z)) * 2.0f;
			y = select(((y < z) & !(x == z)) | (z >= t), sqrt(abs(t)), exp(-y)) + select(x > 0, log(x), tanh(z));
			y /= 3;
		};
		const auto term = [](const auto& x, const auto& y) { return select(x != y, x * y, 0) - 0.5 * y; };
		const Posit guard(3);
		const auto check = [&](std::size_t n, bool withNaR) {
			const std::vector<Posit> x = Operands<Posit>(n, unsigned(n), withNaR), y = Operands<Posit>(n, unsigned(n) + 1, withNaR), z = Operands<Posit>(n + 1, unsigned(n) + 2, withNaR);
			std::vector<Posit> x1(x), y1(y), x2(x), y2(y), x3(x), y3(y);
			for (auto* v : { &x1, &y1, &x2, &y2, &x3, &y3 }) v->push_back(guard);
			posit_approximate::transform(n, everything, x1.data(), y1.data(), z.data());
			posit_approximate::transform_single<Real>(n, everything, x2.data(), y2.data(), z.data());
			const std::size_t half = n / 3;                                      // two threads
			posit_approximate::transform(half, everything, x3.data(), y3.data(), z.data());
			posit_approximate::transform(n - half, everything, x3.data() + half, y3.data() + half, z.data() + half);
			nrOfFailedTests += !Same(x1, x2) + !Same(y1, y2) + !Same(x1, x3) + !Same(y1, y3) + !(x1[n] == guard) + !(y1[n] == guard);
			const double s = posit_approximate::sum(n, term, x.data(), z.data()), t = posit_approximate::sum_single<Real>(n, term, x.data(), z.data());
			nrOfFailedTests += !(s == t || (std::isnan(s) && std::isnan(t)));
		};
		for (std::size_t n = 0; n < 70; ++n) check(n, n % 2 == 0);
		for (std::size_t n : { std::size_t(4095), std::size_t(4097), nrOfRandoms }) check(n, false);

		// the exact value: no difference of numbers that are nearly equal, and at most 5 roundings
		const std::size_t n = nrOfRandoms;
		const std::vector<Posit> x = Normal<Posit>(n, 1, 1.0), y = Normal<Posit>(n, 2, 1.0);
		std::vector<Posit> r(n);
		posit_approximate::transform(n, [](auto& z, const auto& a, const auto& b) { z = sqrt(a * a + b * b) / (1 + abs(a)); }, r.data(), x.data(), y.data());
		const double unit = std::is_same_v<Real, float> ? 0x1p-24 : 0x1p-52;     // a double is no better than the value it is compared with
		std::size_t differ = 0;
		Reference product;
		for (std::size_t i = 0; i < n; ++i) {
			const double a(x[i]), b(y[i]), value = std::sqrt(a * a + b * b) / (1.0 + std::fabs(a));
			nrOfFailedTests += !Within(r[i], value, 5.0 * unit * value);
			differ += !(r[i] == Posit(value));
			product.add(a, b);
		}
		if (reportTestCases) std::cerr << type_tag(Posit()) << ": " << 100.0 * double(differ) / double(n) << " percent of the elements differ\n";
		nrOfFailedTests += double(differ) > 0.002 * double(n);
		// every product has one rounding, if any, and doubles collect blocks in at least 8 sums
		const double error = unit + (double(posit_approximate::sum_block) / 8.0 + double(n) / double(posit_approximate::sum_block) + 4.0) * 0x1p-53;
		nrOfFailedTests += !(std::fabs(posit_approximate::sum(n, [](const auto& a, const auto& b) { return a * b; }, x.data(), y.data()) - product.value()) <= error * product.size);

		// native arrays of both kinds take part
		std::vector<float> f(n);
		std::vector<double> d(n);
		posit_approximate::transform(n, [](auto& u, auto& v, const auto& a, const auto& b) { u = a - b; v = a * b; }, f.data(), d.data(), x.data(), y.data());
		for (std::size_t i = 0; i < n; ++i) {
			const double a(x[i]), b(y[i]);
			nrOfFailedTests += f[i] != float(a - b);
			nrOfFailedTests += d[i] != a * b;
		}
		return nrOfFailedTests;
	}

	/// exp, log and tanh against the correctly rounded functions, for all arguments of up to 16 bits
	template<typename Posit>
	int VerifyFunctions(bool reportTestCases, std::size_t most) {
		std::vector<Posit> x;
		if constexpr (Posit::nbits <= 16) {
			x.resize(std::size_t(1) << Posit::nbits);
			for (std::size_t i = 0; i < x.size(); ++i) x[i].setbits(i);
		}
		else x = Operands<Posit>(20000, 7, true);
		std::vector<Posit> r(x.size());
		int nrOfFailedTests = 0;
		const auto check = [&](const char* name, auto native, auto exact) {
			posit_approximate::transform(x.size(), native, r.data(), std::as_const(x).data());
			std::size_t differ = 0;
			for (std::size_t i = 0; i < x.size(); ++i) {
				const Posit reference = exact(x[i]);
				if (r[i] == reference) continue;
				++differ;
				nrOfFailedTests += r[i].isnar() || reference.isnar() || Units(r[i], reference) > 1;
			}
			if (reportTestCases) std::cerr << type_tag(Posit()) << ": " << differ << " results of " << name << " differ\n";
			nrOfFailedTests += differ > most;
		};
		check("exp", [](auto& y, const auto& a) { y = exp(a); }, [](const Posit& a) { return exp(a); });
		check("log", [](auto& y, const auto& a) { y = log(a); }, [](const Posit& a) { return log(a); });
		check("tanh", [](auto& y, const auto& a) { y = tanh(a); }, [](const Posit& a) { return tanh(a); });
		return nrOfFailedTests;
	}

	/// functions: how many results of a function differ from the correctly rounded ones
	template<typename Posit>
	int VerifyApproximate(bool reportTestCases, std::size_t nrOfRandoms, std::size_t functions) {
		int nrOfFailedTestCases = 0;
		const std::string tag = type_tag(Posit());
		nrOfFailedTestCases += ReportTestResult(VerifyMatmul<Posit>(reportTestCases, posit_approximate::adds_floats<Posit> ? 100 : 10), tag, "matrix products");
		if constexpr (posit_approximate::adds_floats<Posit>) nrOfFailedTestCases += ReportTestResult(VerifyShare<Posit>(reportTestCases, 0.005), tag, "share of entries that differ");
		int nrOfFailedTests = VerifyConversions<Posit, double>(reportTestCases);
		if constexpr (posit_approximate::fits_single<Posit>) nrOfFailedTests += VerifyConversions<Posit, float>(reportTestCases);
		nrOfFailedTestCases += ReportTestResult(nrOfFailedTests, tag, "native numbers and back");
		nrOfFailedTestCases += ReportTestResult(VerifyTransform<Posit>(reportTestCases, nrOfRandoms), tag, "formulas over arrays");
		nrOfFailedTestCases += ReportTestResult(VerifyFunctions<Posit>(reportTestCases, functions), tag, "exp, log, tanh");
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
	std::string test_suite  = "posit approximate batch operations validation";
	bool reportTestCases    = false;
	int nrOfFailedTestCases = 0;

	ReportTestSuiteHeader(test_suite, reportTestCases);

#if MANUAL_TESTING
	nrOfFailedTestCases += VerifyApproximate<posit<16, 1>>(true, 10000, 13);
	ReportTestSuiteResults(test_suite, nrOfFailedTestCases);
	return EXIT_SUCCESS;
#else

	// the limits are those of the documentation
#if REGRESSION_LEVEL_1
	nrOfFailedTestCases += VerifyApproximate<posit< 8, 0>>(reportTestCases, 20000, 0);
	nrOfFailedTestCases += VerifyApproximate<posit<16, 1>>(reportTestCases, 100000, 13);
	nrOfFailedTestCases += VerifyApproximate<posit<16, 2>>(reportTestCases, 100000, 13);
	nrOfFailedTestCases += VerifyApproximate<posit<32, 2>>(reportTestCases, 100000, 0);
#endif

#if REGRESSION_LEVEL_2
	nrOfFailedTestCases += VerifyApproximate<posit< 8, 2>>(reportTestCases, 20000, 0);
	nrOfFailedTestCases += VerifyApproximate<posit<16, 3, std::uint16_t>>(reportTestCases, 100000, 0);
#endif

#if REGRESSION_LEVEL_3
	// without vector code: one element at a time
	nrOfFailedTestCases += VerifyApproximate<posit<24, 1>>(reportTestCases, 100000, 0);
#endif

#if REGRESSION_LEVEL_4
	nrOfFailedTestCases += ReportTestResult(VerifyMatmul<posit<16, 1>>(reportTestCases, 2000), type_tag(posit<16, 1>()), "matrix products");
	nrOfFailedTestCases += ReportTestResult(VerifyMatmul<posit<16, 2>>(reportTestCases, 2000), type_tag(posit<16, 2>()), "matrix products");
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
