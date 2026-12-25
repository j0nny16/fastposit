// batch_sums.cpp: test suite runner for sums of products of posits: matrix products, dot products and sums
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// batch.cpp compares random products of matrices with a quire. Here are the cases that random operands miss: products
// without terms, rows or columns, a NaR and a zero in every place, sums that are a tie or nearly one, sums at the bound
// where integers overflow, single sums of any length, other orders in memory, and the error bounds themselves
#include <universal/utility/directives.hpp>
// the reference is the quire: a NaR has to come out as a NaR, not as an exception
#define POSIT_THROW_ARITHMETIC_EXCEPTION 0
#include <universal/number/posit/posit.hpp>
#include <universal/number/posit/batch.hpp>
#include <universal/verification/test_suite.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace {

	using namespace sw::universal;

	template<typename Posit>
	bool Same(const Posit& a, const Posit& b) { return a.isnar() ? b.isnar() : a == b; }

	template<typename Posit>
	int Report(const char* what, const Posit& result, const Posit& reference, bool reportTestCases) {
		if (Same(result, reference)) return 0;
		if (reportTestCases) std::cerr << "FAIL " << what << ": " << to_binary(result) << " instead of " << to_binary(reference) << '\n';
		return 1;
	}

	// c + the sum of a(k) b(k) in a quire
	template<typename Posit, typename A, typename B>
	Posit InQuire(std::size_t K, const A& a, const B& b, const Posit& c) {
		quire<Posit> q;
		q = c;
		for (std::size_t k = 0; k < K; ++k) q += quire_mul(a(k), b(k));
		return quire_resolve(q);
	}

	/// c(j) + sum of a(i, k) b(k, j): a and b are stored row by row, an empty c stands for zeros
	template<typename Posit>
	struct Product {
		std::size_t rows, columns, K;
		std::vector<Posit> a, b, c;
	};

	/// one product by all functions that compute such a thing, for several orders in memory
	template<typename Posit>
	int VerifyProduct(const char* what, const Product<Posit>& m, bool reportTestCases) {
		constexpr unsigned nbits = Posit::nbits, es = Posit::es;
		using View = posit_batch::matrix_view<Posit>;
		const std::size_t rows = m.rows, columns = m.columns, K = m.K, n = rows * columns;
		const Posit* const c = m.c.empty() ? nullptr : m.c.data();
		int nrOfFailedTests = 0;
		std::vector<Posit> reference(n), r(n), at(rows * K), bt(K * columns);
		for (std::size_t i = 0; i < rows; ++i) for (std::size_t j = 0; j < columns; ++j)
			reference[i * columns + j] = InQuire(K, [&](std::size_t k) { return m.a[i * K + k]; }, [&](std::size_t k) { return m.b[k * columns + j]; }, c != nullptr ? c[j] : Posit(0));
		const auto compare = [&](const char* how) {
			for (std::size_t i = 0; i < n; ++i) nrOfFailedTests += Report((std::string(what) + ", " + how).c_str(), r[i], reference[i], reportTestCases);
			for (Posit& p : r) p = 7;
		};
		posit_batch::matmul(rows, columns, K, View{ m.a.data(), std::ptrdiff_t(K), 1 }, View{ m.b.data(), std::ptrdiff_t(columns), 1 }, c, r.data(), columns);
		compare("row by row");
		for (std::size_t i = 0; i < rows; ++i) for (std::size_t k = 0; k < K; ++k) at[k * rows + i] = m.a[i * K + k];
		for (std::size_t j = 0; j < columns; ++j) for (std::size_t k = 0; k < K; ++k) bt[j * K + k] = m.b[k * columns + j];
		posit_batch::matmul(rows, columns, K, View{ at.data(), 1, std::ptrdiff_t(rows) }, View{ bt.data(), 1, std::ptrdiff_t(K) }, c, r.data(), columns);
		compare("column by column");
#if POSIT_BATCH_AVX2
		if constexpr (posit_batch::vectorizable<nbits, es, typename Posit::BlockType>) {
			if (posit_batch::available()) {
				// the parts that threads use: b packed once, a in any memory, results column by column
				using bt_ = typename Posit::BlockType;
				using Real = std::conditional_t<nbits == 8, float, double>;
				std::vector<std::ptrdiff_t> a_row(rows), a_column(K), b_row(columns), b_column(K), out_row(rows);
				for (std::size_t i = 0; i < rows; ++i) { a_row[i] = std::ptrdiff_t(i); out_row[i] = std::ptrdiff_t(i); }
				for (std::size_t k = 0; k < K; ++k) { a_column[k] = std::ptrdiff_t(k * rows); b_column[k] = std::ptrdiff_t(k); }
				for (std::size_t j = 0; j < columns; ++j) b_row[j] = std::ptrdiff_t(j * K);
				const posit_batch::extent range_a = posit_batch::extent_of(at.data(), at.size()), range_b = posit_batch::extent_of(bt.data(), bt.size());
				std::vector<Real> numbers(at.size());
				if (!at.empty()) posit_batch::decode(at.data(), at.size(), numbers.data());
				const posit_batch::operand<Real> a{ numbers.data(), a_row.data(), a_column.data() };
				const posit_batch::operand<Posit> b{ bt.data(), b_row.data(), b_column.data() };
				std::vector<Posit> transposed(n);
				const posit_batch::destination<Posit> out{ transposed.data(), out_row.data(), std::ptrdiff_t(rows) };
				const auto transpose = [&] { for (std::size_t i = 0; i < rows; ++i) for (std::size_t j = 0; j < columns; ++j) r[i * columns + j] = transposed[j * rows + i]; };
				posit_batch::multiply(a, range_a, rows, b, range_b, columns, K, c, out);
				transpose();
				compare("multiply");
				const posit_batch::products<nbits, es, bt_, Real> packed(b, range_b, columns, K, c);
				packed.run(a, range_a, 0, rows / 3, out);
				packed.run(a, range_a, rows / 3, rows, out);
				transpose();
				compare("products");
				if (nbits == 8) {                                                // 16 bits and more are no floats
					posit_batch::multiply_native<double>(posit_batch::operand<Posit>{ at.data(), a_row.data(), a_column.data() }, range_a, rows, b, range_b, columns, K, c, out);
					transpose();
					compare("doubles");
				}
			}
		}
#endif
		// a few entries as dot products
		for (std::size_t i = 0; i < rows; i += 1 + rows / 3) for (std::size_t j = 0; j < columns; j += 1 + columns / 3) {
			if (c != nullptr) continue;
			const Posit& expected = reference[i * columns + j];
			nrOfFailedTests += Report("fdp of arrays", posit_batch::fdp(K, m.a.data() + i * K, 1, m.b.data() + j, columns), expected, reportTestCases);
			nrOfFailedTests += Report("fdp of arrays without steps", posit_batch::fdp(K, m.a.data() + i * K, bt.data() + j * K), expected, reportTestCases);
			const std::vector<Posit> x(m.a.data() + i * K, m.a.data() + (i + 1) * K), y(bt.data() + j * K, bt.data() + (j + 1) * K);
			nrOfFailedTests += Report("fdp of vectors", fdp(x, y), expected, reportTestCases);
			if (K == 0) continue;
			const std::vector<Posit> column(m.b.data() + j, m.b.data() + m.b.size());
			nrOfFailedTests += Report("fdp of vectors with steps", fdp_stride((K - 1) * columns + 1, x, 1, column, columns), expected, reportTestCases);
		}
		return nrOfFailedTests;
	}

	/// a random posit: any encoding, or a normally distributed value
	template<typename Posit, typename Generator>
	Posit AnyPosit(Generator& generator) {
		Posit p;
		if (generator() % 2 != 0) return p = std::normal_distribution<double>(0.0, 1.0)(generator);
		p.setbits(generator());
		if (p.isnar()) p = 0;
		return p;
	}
	template<typename Posit, typename Generator>
	std::vector<Posit> Random(std::size_t n, Generator& generator) {
		std::vector<Posit> x(n);
		for (Posit& p : x) p = AnyPosit<Posit>(generator);
		return x;
	}

	/// products without terms, rows or columns, and with one of them
	template<typename Posit>
	int VerifyEmptyProducts(bool reportTestCases) {
		std::mt19937_64 generator(1);
		int nrOfFailedTests = 0;
		for (std::size_t rows : { 0, 1, 9, 300 }) for (std::size_t columns : { 0, 1, 9, 40 }) for (std::size_t K : { 0, 1, 3 }) {
			Product<Posit> m{ rows, columns, K, Random<Posit>(rows * K, generator), Random<Posit>(K * columns, generator), {} };
			nrOfFailedTests += VerifyProduct("empty product", m, reportTestCases);
			m.c = Random<Posit>(columns, generator);
			nrOfFailedTests += VerifyProduct("empty product plus c", m, reportTestCases);
		}
		const std::vector<Posit> none;
		nrOfFailedTests += Report("fdp of nothing", fdp(none, none), Posit(0), reportTestCases);
		nrOfFailedTests += Report("fused_sum of nothing", posit_batch::fused_sum(0, none.data()), Posit(0), reportTestCases);
		return nrOfFailedTests;
	}

	/// a NaR and a zero in every place: a zero makes up for a NaR, as in a quire
	template<typename Posit>
	int VerifySpecialValues(bool reportTestCases) {
		std::mt19937_64 generator(2);
		int nrOfFailedTests = 0;
		Posit nar;
		nar.setnar();
		for (std::size_t K : { 1, 2, 3, 7, 8, 9, 17, 33 }) {
			for (std::size_t k = 0; k < K; ++k) for (int kind = 0; kind < 4; ++kind) {
				Product<Posit> m{ 3, 5, K, Random<Posit>(3 * K, generator), Random<Posit>(K * 5, generator), {} };
				if (kind & 1) m.a[K + k] = nar; else m.b[k * 5 + 2] = nar;
				if (kind & 2) { if (kind & 1) m.b[k * 5 + 2] = 0; else m.a[K + k] = 0; }
				nrOfFailedTests += VerifyProduct("NaR", m, reportTestCases);
				if (k == 0) { m.c = Random<Posit>(5, generator); m.c[3] = nar; nrOfFailedTests += VerifyProduct("NaR plus c", m, reportTestCases); }
				std::vector<Posit> x = Random<Posit>(K, generator);
				if (kind != 0) x[k] = kind == 1 ? nar : Posit(0);
				quire<Posit> q;
				for (const Posit& p : x) q += p;
				nrOfFailedTests += Report("fused_sum", posit_batch::fused_sum(K, x.data()), quire_resolve(q), reportTestCases);
			}
		}
		return nrOfFailedTests;
	}

	/// the terms x(k) y(k) in another order
	template<typename Posit, typename Generator>
	void Shuffle(std::vector<Posit>& x, std::vector<Posit>& y, Generator& generator) {
		for (std::size_t i = x.size(); i > 1; --i) { const std::size_t j = generator() % i; std::swap(x[i - 1], x[j]); std::swap(y[i - 1], y[j]); }
	}

	/// Sums that are halfway between two posits, or off by the smallest product: p + step / 2 +- minpos^2, in any order, between
	/// terms that cancel
	template<typename Posit>
	int VerifyTies(bool reportTestCases, unsigned nrOfRandoms) {
		std::mt19937_64 generator(3);
		int nrOfFailedTests = 0;
		const Posit one(1), minpos(SpecificValue::minpos);
		for (unsigned n = 0; n < nrOfRandoms; ++n) {
			Posit p, next;
			p.setbits(generator() >> (generator() % Posit::nbits));
			if (p.iszero() || p.isnar()) continue;
			if (p.isneg()) p = -p;
			next = p;
			++next;
			const double half = 0.5 * (double(next) - double(p));
			if (next.isnar() || double(Posit(half)) != half) continue;
			std::vector<Posit> x{ p, Posit(half) }, y{ one, one };
			const unsigned kind = unsigned(generator() % 4);
			if (kind != 0) { x.push_back(kind == 1 ? minpos : kind == 2 ? -minpos : Posit(0)); y.push_back(minpos); }
			for (std::size_t pairs = generator() % 3 == 0 ? generator() % 40 : 0; pairs > 0; --pairs) {
				const Posit u = AnyPosit<Posit>(generator), v = AnyPosit<Posit>(generator);
				x.push_back(u); y.push_back(v); x.push_back(-u); y.push_back(v);
			}
			if (generator() % 2 != 0) for (Posit& u : x) u = -u;
			Shuffle(x, y, generator);
			const Posit expected = InQuire(x.size(), [&](std::size_t k) { return x[k]; }, [&](std::size_t k) { return y[k]; }, Posit(0));
			nrOfFailedTests += Report("tie, fdp of vectors", fdp(x, y), expected, reportTestCases);
			nrOfFailedTests += Report("tie, fdp of arrays", posit_batch::fdp(x.size(), x.data(), y.data()), expected, reportTestCases);
			if (n % 16 == 0) nrOfFailedTests += VerifyProduct("tie", Product<Posit>{ 1, 1, x.size(), x, y, {} }, reportTestCases);
			if (kind <= 1) {                                                     // without products
				std::vector<Posit> z{ p, Posit(half) };
				if (kind == 1) z.push_back(n % 2 != 0 ? minpos : -minpos);
				for (std::size_t i = 0; i < x.size(); ++i) { z.push_back(x[i]); z.push_back(-x[i]); }
				quire<Posit> q;
				for (const Posit& u : z) q += u;
				nrOfFailedTests += Report("tie, fused_sum", posit_batch::fused_sum(z.size(), z.data()), quire_resolve(q), reportTestCases);
			}
		}
		return nrOfFailedTests;
	}

	/// Terms of any size that cancel completely, and one to four products of the smallest posits, which are the result: a native sum
	/// has lost them, and is 0 or of the size of its error
	template<typename Posit>
	int VerifyCancellation(bool reportTestCases, unsigned nrOfRandoms) {
		std::mt19937_64 generator(8);
		int nrOfFailedTests = 0;
		const auto any = [&](std::uint64_t encoding) { Posit p; p.setbits(encoding); return p.isnar() ? Posit(1) : p; };
		for (unsigned n = 0; n < nrOfRandoms; ++n) {
			std::vector<Posit> x, y;
			for (std::size_t pairs = 1 + generator() % (n % 16 == 0 ? 300 : 12); pairs > 0; --pairs) {
				const Posit u = any(generator()), v = any(generator());
				x.push_back(u); y.push_back(v); x.push_back(-u); y.push_back(v);
			}
			std::vector<Posit> z(x);
			for (std::size_t left = 1 + generator() % 4; left > 0; --left) {
				const Posit u = any(1 + generator() % 40), v = any(1 + generator() % 40);
				x.push_back(generator() % 2 != 0 ? u : -u); y.push_back(v); z.push_back(x.back());
			}
			Shuffle(x, y, generator);
			nrOfFailedTests += VerifyProduct("cancellation", Product<Posit>{ 1, 1, x.size(), x, y, {} }, reportTestCases);
			std::vector<Posit> same(z);
			Shuffle(z, same, generator);
			quire<Posit> q;
			for (const Posit& u : z) q += u;
			nrOfFailedTests += Report("cancellation, fused_sum", posit_batch::fused_sum(z.size(), z.data()), quire_resolve(q), reportTestCases);
		}
		return nrOfFailedTests;
	}

	/// The largest sums of a number of terms: all of one sign, or as much of the other sign behind them
	template<typename Posit>
	int VerifyLargeSums(bool reportTestCases, std::size_t most) {
		std::mt19937_64 generator(4);
		int nrOfFailedTests = 0;
		const Posit maxpos(SpecificValue::maxpos);
		for (std::size_t K : { 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 8191, 8192, 8193, 70000 }) {
			if (K > most) break;
			for (const Posit& v : { maxpos, Posit(1), Posit(1.9), Posit(-3.4), Posit(0.3) }) for (int kind = 0; kind < 3; ++kind) {
				Product<Posit> m{ 2, 3, K, std::vector<Posit>(2 * K, v), std::vector<Posit>(3 * K, v), {} };
				if (kind != 0) for (std::size_t k = K / 2; k < K; ++k) for (std::size_t j = 0; j < 3; ++j) m.b[3 * k + j] = -v;
				if (kind == 2) for (std::size_t k = 0; k < K; k += 7) { m.a[K + k] = AnyPosit<Posit>(generator); m.b[3 * k + 1] = AnyPosit<Posit>(generator); }
				nrOfFailedTests += VerifyProduct("large sum", m, reportTestCases);
			}
		}
		// Many posits of one sign, and as much of the other sign in fewer terms behind them: no partial sum may overflow, and the
		// result does not saturate, which would hide it
		constexpr std::size_t K = 8192;
		if (K <= most) for (std::size_t factor = 2; factor <= K / 2; factor *= 2) for (unsigned round = 0; round < 30; ++round) {
			const Posit p = AnyPosit<Posit>(generator), other = Posit(-double(factor) * double(p));
			std::vector<Posit> x(K, p);
			x.resize(K + K / factor, other);
			const std::vector<Posit> ones(x.size(), Posit(1));
			const Posit expected = InQuire(x.size(), [&](std::size_t k) { return x[k]; }, [&](std::size_t) { return Posit(1); }, Posit(0));
			nrOfFailedTests += Report("large sum, fused_sum", posit_batch::fused_sum(x.size(), x.data()), expected, reportTestCases);
			nrOfFailedTests += Report("large sum, fdp", posit_batch::fdp(x.size(), x.data(), ones.data()), expected, reportTestCases);
		}
		return nrOfFailedTests;
	}

	/// random products, some with a few terms far below the other ones, or with a sum that nearly cancels
	template<typename Posit>
	int VerifyRandomProducts(bool reportTestCases, unsigned nrOfRounds) {
		std::mt19937_64 generator(5);
		std::normal_distribution<double> normal(0.0, 0.5);
		int nrOfFailedTests = 0;
		for (unsigned round = 0; round < nrOfRounds; ++round) {
			Product<Posit> m{ 1 + generator() % 20, 1 + generator() % 40, 1 + generator() % (round % 4 == 0 ? 1200 : 90), {}, {}, {} };
			if (round % 16 == 5) { m.rows = 257 + generator() % 20; m.columns = 1 + generator() % 9; m.K = 1 + generator() % 9; }
			m.a.resize(m.rows * m.K); m.b.resize(m.K * m.columns);
			for (std::vector<Posit>* x : { &m.a, &m.b }) for (Posit& p : *x) {
				p = normal(generator);
				if (round % 3 == 1 && generator() % 200 == 0) p.setbits(1 + generator() % 9);
				if (round % 3 == 2) p = AnyPosit<Posit>(generator);
				if (round % 7 == 3 && generator() % 2 != 0) p = 0;
			}
			if (round % 5 == 4 && m.K >= 4) {
				for (std::size_t i = 0; i < m.rows; ++i) for (std::size_t k = 0; k < m.K / 2; ++k) m.a[i * m.K + m.K / 2 + k] = -m.a[i * m.K + k];
				for (std::size_t k = 0; k < m.K / 2; ++k) for (std::size_t j = 0; j < m.columns; ++j) m.b[(m.K / 2 + k) * m.columns + j] = m.b[k * m.columns + j];
			}
			if (round % 2 != 0) m.c = Random<Posit>(m.columns, generator);
			nrOfFailedTests += VerifyProduct("random product", m, reportTestCases);
		}
		return nrOfFailedTests;
	}

	/// Single sums of neighbors in memory, of lengths around those where the code changes. The largest encoding, which gives integers
	/// their step, takes all values; the others are of its size, or a few or all of them are any smaller ones. Every third sum is a
	/// tie or next to one, and every fourth has a NaR somewhere, half of them times zero. Every fifth has values for which an
	/// integer is off by half a step, all in one direction and next to a tie, or the largest integers only
	template<typename Posit>
	int VerifyLongSums(bool reportTestCases, unsigned nrOfRounds) {
		std::mt19937_64 generator(9);
		int nrOfFailedTests = 0;
		constexpr std::uint64_t most = (std::uint64_t(1) << (Posit::nbits - 1)) - 1;      // maxpos
		Posit nar;
		nar.setnar();
		std::size_t settled = 0, sums = 0;
		(void)settled; (void)sums;
		for (std::size_t K : { 31, 32, 33, 47, 48, 49, 63, 64, 65, 80, 95, 96, 97, 127, 128, 129, 159, 160, 161, 200, 255, 256, 257, 288, 511, 512, 513, 1000, 2047, 2048, 2049, 2081, 4097 }) {
			for (unsigned round = 0; round < (K > 600 ? nrOfRounds / 8 : nrOfRounds); ++round) {
				const auto values = [&](std::uint64_t largest) {
					std::vector<Posit> x(K);
					const std::uint64_t spread = generator() % 4 == 0 ? largest : 1 + largest / 3;
					for (Posit& p : x) { p.setbits(largest - generator() % spread); if (generator() % 2 != 0) p = -p; }
					for (std::size_t small = generator() % 3; small > 0; --small) x[generator() % K].setbits(generator() % (largest + 1));
					x[generator() % K].setbits(largest);
					return x;
				};
				std::vector<Posit> x = values(1 + (Posit::nbits == 8 ? round : generator()) % most), y = values(1 + generator() % most);
				if (round % 3 == 0) {                                            // terms that cancel, and p + half of the next step
					for (std::size_t k = 0; k + 1 < K; k += 2) { x[k + 1] = -x[k]; y[k + 1] = y[k]; }
					Posit p, next;
					p.setbits(1 + generator() % (most - 1));
					next = p;
					++next;
					x[0] = p; x[1] = Posit(0.5 * (double(next) - double(p))); y[0] = y[1] = 1;
					if (K % 2 != 0) { x[K - 1] = round % 2 != 0 ? Posit(0) : Posit(SpecificValue::minpos); y[K - 1] = 1; }
					if (round % 4 >= 2) for (Posit& u : x) u = -u;
					Shuffle(x, y, generator);
				}
				if (round % 5 == 4) {
					Posit most_bits(2);                                          // the largest one below 2
					--most_bits;
					for (std::size_t k = 0; k < K; ++k) x[k] = y[k] = round % 2 != 0 ? most_bits : Posit(0);
					const Posit p = Posit(double(1 + generator() % 31) / 16.0) * Posit(std::ldexp(1.0, int(generator() % 11)));
					if (round % 2 == 0) {                                        // p + half of the next step - d steps of the integers + r halves of one
						Posit next(p);
						++next;
						const double step = std::ldexp(1.0, std::ilogb(double(p)) - 12);
						const std::size_t r = K > 40 ? generator() % std::min<std::size_t>(K - 40, 64) : 0;
						x[0] = p; x[1] = Posit(0.5 * (double(next) - double(p))); x[2] = Posit(-step * double(generator() % (r + 2)));
						for (Posit& v : y) v = 1;
						for (std::size_t k = 0; k < r; ++k) {                    // not among the first 32, which are a sample
							x[K - 1 - k] = Posit(0.5 * step);
							if (round % 4 == 0) y[K - 1 - k] = most_bits;
						}
					}
				}
				if (round % 4 == 1) {
					const std::size_t k = generator() % K;
					(round % 8 == 1 ? x : y)[k] = nar;
					if (round % 16 >= 8) (round % 8 == 1 ? y : x)[k] = 0;
				}
				const Posit product = InQuire(K, [&](std::size_t k) { return x[k]; }, [&](std::size_t k) { return y[k]; }, Posit(0));
				const Posit sum = InQuire(K, [&](std::size_t k) { return x[k]; }, [&](std::size_t) { return Posit(1); }, Posit(0));
				nrOfFailedTests += Report("long sum, fdp", posit_batch::fdp(K, x.data(), y.data()), product, reportTestCases);
				nrOfFailedTests += Report("long sum, fused_sum", posit_batch::fused_sum(K, x.data()), sum, reportTestCases);
#if POSIT_BATCH_AVX2
				if constexpr (Posit::nbits == 8 && Posit::es <= 2) {             // the integers alone, for any length that they can
					if (K < 32 || !posit_batch::available()) continue;
					Posit r;
					posit_sums::code e = 0;
					if (posit_batch::sum_integers<true>(K, x.data(), y.data(), e)) { ++settled; r.setbits(e); nrOfFailedTests += Report("long sum, integers", r, product, reportTestCases); }
					if (posit_batch::sum_integers<false>(K, x.data(), x.data(), e)) { ++settled; r.setbits(e); nrOfFailedTests += Report("long sum, integers without products", r, sum, reportTestCases); }
					sums += 2;
				}
#endif
			}
		}
#if POSIT_BATCH_AVX2
		if (settled < sums / 4) ++nrOfFailedTests;       // the test says nothing
#endif
		return nrOfFailedTests;
	}

#if POSIT_BATCH_AVX2
	// x + y rounded to odd: a later rounding to a posit is that of the exact sum
	double OddSum(double x, double y) {
		volatile double s = x + y, z = s - x, u = s - z;
		const double error = (x - u) + (y - z);
		std::uint64_t bits;
		const double sum = s;
		std::memcpy(&bits, &sum, sizeof bits);
		if (error != 0.0 && bits % 2 == 0) bits += ((error > 0.0) == (sum > 0.0)) ? 1 : -1;
		double odd;
		std::memcpy(&odd, &bits, sizeof odd);
		return odd;
	}

	/// The rounding of sums with an error bound: where it says that the bound settles a sum, both ends of the interval round to the
	/// posit it gives. The sums are close to the numbers halfway between two posits, to posits and to powers of two
	template<unsigned nbits, unsigned es, typename Real>
	int VerifySettledSums(bool reportTestCases, unsigned nrOfRandoms) {
		using Posit = posit<nbits, es>;
		std::mt19937_64 generator(6);
		const auto fraction = [&] { return double(generator() >> 11) * 0x1p-53 - 0.5; };
		constexpr int digits = std::numeric_limits<Real>::digits;
		int nrOfFailedTests = 0;
		std::uint64_t settled = 0;
		for (unsigned n = 0; n < nrOfRandoms; ++n) {
			alignas(32) Real s[8], e[8], scaled[8];
			alignas(32) Posit out[8];
			const Real row = Real(std::ldexp(1.0, int(generator() % 5) - 2));
			for (int j = 0; j < 8; ++j) {
				posit<nbits + 1, es> between;                                    // halfway between two posits
				between.setbits((generator() >> (generator() % nbits)) | 1u);
				double m = between.isnar() ? 1.0 : std::fabs(double(between));
				Posit p(m);
				if (generator() % 3 == 0) m = double(p);
				if (generator() % 3 == 0) m = std::ldexp(1.0, std::ilogb(m));
				const double away = generator() % 4 == 0 ? 0.0 : std::ldexp(fraction(), -int(generator() % digits));
				s[j] = Real(m * (1.0 + away));
				const double d = std::fabs(double(s[j]) - m);
				e[j] = Real(generator() % 3 != 0 ? d * (1.0 + std::ldexp(fraction(), -int(generator() % digits))) : std::fabs(double(s[j])) * std::ldexp(1.0, -int(generator() % 60)));
				if (generator() % 2 != 0) s[j] = -s[j];
				scaled[j] = e[j] / row;
			}
			std::uint8_t open = 0;
			posit_batch::round_row<nbits, es>(s, scaled, row, 8, out, &open);
			for (int j = 0; j < 8; ++j) {
				if ((open >> j) % 2 != 0) continue;
				++settled;
				const Posit low(OddSum(double(s[j]), -double(e[j]))), high(OddSum(double(s[j]), double(e[j])));
				nrOfFailedTests += Report("lower end", out[j], low, reportTestCases) + Report("upper end", out[j], high, reportTestCases);
			}
			posit_batch::encode_row<nbits, es>(s, 8, out);
			for (int j = 0; j < 8; ++j) nrOfFailedTests += Report("exact sum", out[j], Posit(double(s[j])), reportTestCases);
		}
		return nrOfFailedTests + int(settled < nrOfRandoms);                     // or the test says nothing
	}

	/// 16-bit integers multiplied and added by one instruction or by two: the same sums, those that overflow included
	int VerifyIntegerKernels(bool reportTestCases) {
		int nrOfFailedTests = 0;
#if POSIT_BATCH_VNNI
		if (!posit_batch::has_vnni()) return 0;
		std::mt19937_64 generator(7);
		alignas(64) std::int16_t a[6][64], b[5 * 64 * 16];
		for (auto& row : a) for (std::int16_t& x : row) x = std::int16_t(generator());
		for (std::int16_t& x : b) x = std::int16_t(generator());
		const std::int16_t* rows[6] = { a[0], a[1], a[2], a[3], a[4], a[5] };
		for (posit_batch::gather how : { posit_batch::gather::first, posit_batch::gather::add, posit_batch::gather::halves }) for (std::size_t R = 1; R <= 6; ++R) for (bool several : { false, true }) {
			const auto one = posit_batch::integer_kernels<true>(how, several)[R], two = posit_batch::integer_kernels<false>(how, several)[R];
			if (one == nullptr) continue;
			alignas(32) std::int32_t s[2][2 * 16 * 6 * 5];
			for (auto& sums : s) for (std::size_t i = 0; i < 2 * 16 * 6 * 5; ++i) sums[i] = std::int32_t(i * 1234567u);
			one(32, rows, b, 64 * 16, s[0], 6, 16 * 6 * 5);
			two(32, rows, b, 64 * 16, s[1], 6, 16 * 6 * 5);
			if (std::memcmp(s[0], s[1], sizeof s[0]) != 0) {
				++nrOfFailedTests;
				if (reportTestCases) std::cerr << "FAIL kernel of " << R << " rows\n";
			}
		}
#else
		(void)reportTestCases;
#endif
		return nrOfFailedTests;
	}
#endif

	template<typename Posit>
	int VerifyBatchSums(bool reportTestCases, unsigned nrOfRandoms, unsigned nrOfRounds, std::size_t mostTerms) {
		int nrOfFailedTestCases = 0;
		const std::string tag = type_tag(Posit());
		nrOfFailedTestCases += ReportTestResult(VerifyEmptyProducts<Posit>(reportTestCases), tag, "empty products");
		nrOfFailedTestCases += ReportTestResult(VerifySpecialValues<Posit>(reportTestCases), tag, "NaR and zero");
		nrOfFailedTestCases += ReportTestResult(VerifyTies<Posit>(reportTestCases, nrOfRandoms), tag, "ties");
		nrOfFailedTestCases += ReportTestResult(VerifyCancellation<Posit>(reportTestCases, nrOfRandoms / 2), tag, "cancellation");
		nrOfFailedTestCases += ReportTestResult(VerifyLargeSums<Posit>(reportTestCases, mostTerms), tag, "large sums");
		nrOfFailedTestCases += ReportTestResult(VerifyLongSums<Posit>(reportTestCases, nrOfRandoms / 10), tag, "long sums");
		nrOfFailedTestCases += ReportTestResult(VerifyRandomProducts<Posit>(reportTestCases, nrOfRounds), tag, "random products");
#if POSIT_BATCH_AVX2
		constexpr unsigned nbits = Posit::nbits, es = Posit::es;
		if constexpr (posit_batch::vectorizable<nbits, es, typename Posit::BlockType>) {
			if (posit_batch::available()) {
				nrOfFailedTestCases += ReportTestResult(VerifySettledSums<nbits, es, double>(reportTestCases, 10 * nrOfRandoms), tag, "error bounds of doubles");
				if constexpr (nbits == 8) nrOfFailedTestCases += ReportTestResult(VerifySettledSums<nbits, es, float>(reportTestCases, 10 * nrOfRandoms), tag, "error bounds of floats");
			}
		}
#endif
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
	std::string test_suite  = "posit sums of products validation";
	bool reportTestCases    = false;
	int nrOfFailedTestCases = 0;

	ReportTestSuiteHeader(test_suite, reportTestCases);

#if MANUAL_TESTING
	nrOfFailedTestCases += VerifyBatchSums<posit<16, 1>>(true, 1000, 30, 1025);
	ReportTestSuiteResults(test_suite, nrOfFailedTestCases);
	return EXIT_SUCCESS;
#else

#if REGRESSION_LEVEL_1
	nrOfFailedTestCases += VerifyBatchSums<posit< 8, 0>>(reportTestCases, 5000, 60, 70000);
	nrOfFailedTestCases += VerifyBatchSums<posit< 8, 2>>(reportTestCases, 5000, 60, 70000);
	nrOfFailedTestCases += VerifyBatchSums<posit<16, 1>>(reportTestCases, 5000, 60, 1025);
	nrOfFailedTestCases += VerifyBatchSums<posit<32, 2>>(reportTestCases, 5000, 60, 1025);
#if POSIT_BATCH_AVX2
	nrOfFailedTestCases += ReportTestResult(VerifyIntegerKernels(reportTestCases), "int16", "kernels with and without AVX-VNNI");
#endif
#endif

#if REGRESSION_LEVEL_2
	nrOfFailedTestCases += VerifyBatchSums<posit< 8, 1>>(reportTestCases, 5000, 60, 8193);
	nrOfFailedTestCases += VerifyBatchSums<posit<16, 2>>(reportTestCases, 5000, 60, 1025);
	nrOfFailedTestCases += VerifyBatchSums<posit< 8, 3>>(reportTestCases, 5000, 60, 1025);
	nrOfFailedTestCases += VerifyBatchSums<posit<16, 3, std::uint16_t>>(reportTestCases, 5000, 60, 1025);
	nrOfFailedTestCases += VerifyBatchSums<posit<32, 0>>(reportTestCases, 5000, 60, 1025);
	nrOfFailedTestCases += VerifyBatchSums<posit<32, 3, std::uint32_t>>(reportTestCases, 5000, 60, 1025);
#endif

#if REGRESSION_LEVEL_3
	// without vector code
	nrOfFailedTestCases += VerifyBatchSums<posit< 5, 2>>(reportTestCases, 2000, 20, 129);
	nrOfFailedTestCases += VerifyBatchSums<posit<10, 1>>(reportTestCases, 2000, 20, 129);
	nrOfFailedTestCases += VerifyBatchSums<posit<24, 1>>(reportTestCases, 2000, 20, 129);
	nrOfFailedTestCases += VerifyBatchSums<posit<27, 0>>(reportTestCases, 2000, 20, 129);
	nrOfFailedTestCases += VerifyBatchSums<posit<32, 4>>(reportTestCases, 2000, 20, 129);
	nrOfFailedTestCases += VerifyBatchSums<posit<40, 2>>(reportTestCases, 2000, 20, 129);
#endif

#if REGRESSION_LEVEL_4
	nrOfFailedTestCases += VerifyBatchSums<posit< 8, 0>>(reportTestCases, 200000, 1000, 8193);
	nrOfFailedTestCases += VerifyBatchSums<posit< 8, 1>>(reportTestCases, 200000, 1000, 8193);
	nrOfFailedTestCases += VerifyBatchSums<posit< 8, 2>>(reportTestCases, 200000, 1000, 8193);
	nrOfFailedTestCases += VerifyBatchSums<posit<16, 1>>(reportTestCases, 200000, 1000, 8193);
	nrOfFailedTestCases += VerifyBatchSums<posit<16, 2>>(reportTestCases, 200000, 1000, 8193);
	nrOfFailedTestCases += VerifyBatchSums<posit<32, 2>>(reportTestCases, 200000, 1000, 8193);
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
