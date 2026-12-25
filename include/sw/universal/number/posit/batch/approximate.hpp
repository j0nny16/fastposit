#pragma once
// approximate.hpp: loops over arrays of posits that round less often than posit arithmetic does
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// The functions of batch.hpp give the results of the scalar operators and of the quire, bit for bit. Those of this file
// do not. So nothing else includes it, and everything is in a namespace of its own, sw::universal::posit_approximate:
//
//   matmul      as in batch.hpp, but the sums are native ones, and nothing checks what their roundings did
//   transform   a formula for every element of some arrays, of which only the results are rounded to posits
//   sum         the sum of a formula over all elements of some arrays
//
// Posits of up to 16 bits compute in floats, which have 24 bits where those posits have at most 14, others in doubles.
// The comment of each function tells how large its error is, and where it is safe to use.
//
// The results do not depend on the compiler, nor on the processor, which uses AVX2 if it has it, nor on the place of an
// element in its array: threads may share the rows and columns of a product and the elements of an array in any way.
//
// Single values need no function for the same idea: a loop that keeps its variables in doubles and converts them to
// posits where they are stored, double x(p) ... p = x, computes about ten times as fast as one with posits.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <type_traits>
#include <vector>
#include <universal/number/posit/batch.hpp>
#include <universal/number/posit/batch/numbers.hpp>

namespace sw { namespace universal { namespace posit_approximate {

	using posit_batch::matrix_view;

	/// whether floats hold all numbers of a type, and the products of any two
	template<typename T> inline constexpr bool fits_single = std::is_same_v<T, float>;
	template<unsigned nbits, unsigned es, typename bt>
	inline constexpr bool fits_single<posit<nbits, es, bt>> = nbits <= 16u && posit_word::max_scale<nbits, es> <= 56;

	/// the native type for arrays of these types
	template<typename... T>
	using native_for = std::conditional_t<(fits_single<std::remove_const_t<T>> && ...), float, double>;
	// the same, unless the caller names a type
	template<typename Real, typename... T>
	using chosen = std::conditional_t<std::is_void_v<Real>, native_for<T...>, Real>;

	// posits whose values are all doubles, and native numbers
	template<typename T> inline constexpr bool is_element = std::is_same_v<T, float> || std::is_same_v<T, double>;
	template<unsigned nbits, unsigned es, typename bt> inline constexpr bool is_element<posit<nbits, es, bt>> = posit_word::fits_double<nbits, es>;
	template<typename Real, typename... T>
	inline constexpr bool valid = (is_element<std::remove_const_t<T>> && ...) && (std::is_same_v<Real, double> || (std::is_same_v<Real, float> && (fits_single<std::remove_const_t<T>> && ...)));

	///////////////////////////////////////////////////////////////////
	///   loops over arrays

	// Numbers, once for each T
	template<typename Numbers, typename T> using per = std::enable_if_t<sizeof(T) != 0u, Numbers>;

#if POSIT_BATCH_AVX2
	template<typename T> inline constexpr bool has_vectors = std::is_same_v<T, float> || std::is_same_v<T, double>;
	template<unsigned nbits, unsigned es, typename bt> inline constexpr bool has_vectors<posit<nbits, es, bt>> = posit_batch::vectorizable<nbits, es, bt>;

	template<typename Real, typename T>
	POSIT_AVX2_INLINE void load(numbers<vector_lanes<Real>>& x, const T* p) noexcept {
		if constexpr (std::is_same_v<Real, double>) {
			const posit_batch::eight_doubles d = posit_batch::converting::element<T>::load(p);
			x.part[0] = d.lo; x.part[1] = d.hi;
		}
		else if constexpr (std::is_same_v<T, float>) { x.part[0] = _mm256_loadu_ps(p); x.part[1] = _mm256_loadu_ps(p + 8); }
		else {
			using Eight = posit_batch::eight<T::nbits, T::es, posit_batch::single_lanes>;
			x.part[0] = Eight::load(p).v[0]; x.part[1] = Eight::load(p + 8).v[0];
		}
	}
	template<typename Real, typename T>
	POSIT_AVX2_INLINE void store(T* p, const numbers<vector_lanes<Real>>& x) noexcept {
		if constexpr (std::is_same_v<Real, double>) posit_batch::converting::element<T>::store(p, { x.part[0], x.part[1] });
		else if constexpr (std::is_same_v<T, float>) { _mm256_storeu_ps(p, x.part[0]); _mm256_storeu_ps(p + 8, x.part[1]); }
		else {
			using Eight = posit_batch::eight<T::nbits, T::es, posit_batch::single_lanes>;
			Eight{ { x.part[0] } }.store(p); Eight{ { x.part[1] } }.store(p + 8);
		}
	}
	// the last elements of an array, with zeros behind them
	template<typename Real, typename T>
	POSIT_AVX2_INLINE void load(numbers<vector_lanes<Real>>& x, const T* p, std::size_t here) noexcept {
		constexpr std::size_t size = numbers<vector_lanes<Real>>::size;
		if (here == size) { load(x, p); return; }
		alignas(32) unsigned char part[size * sizeof(T)] = {};
		std::memcpy(part, static_cast<const void*>(p), here * sizeof(T));
		load(x, reinterpret_cast<const T*>(part));
	}
	template<typename Real, typename T>
	POSIT_AVX2_INLINE void store(T* p, const numbers<vector_lanes<Real>>& x, std::size_t here) noexcept {
		constexpr std::size_t size = numbers<vector_lanes<Real>>::size;
		if (here == size) { store(p, x); return; }
		alignas(32) unsigned char part[size * sizeof(T)];
		store(reinterpret_cast<T*>(part), x);
		std::memcpy(static_cast<void*>(p), part, here * sizeof(T));
	}
	template<typename Real, typename T>
	POSIT_AVX2_INLINE void store(const T*, const numbers<vector_lanes<Real>>&, std::size_t) noexcept {}

	// flatten puts the formula into the loop, although it is no function for AVX2
	template<typename Real, typename F, typename... T>
	POSIT_AVX2 __attribute__((flatten)) void transform_vectors(std::size_t n, F f, T*... x) {
		using Numbers = numbers<vector_lanes<Real>>;
		for (std::size_t i = 0; i < n; i += Numbers::size) {
			const std::size_t here = std::min(n - i, Numbers::size);
			[&](per<Numbers, T>... v) POSIT_AVX2_STEP {
				(load(v, x + i, here), ...);
				f(v...);
				(store(x + i, v, here), ...);
			}(per<Numbers, T>()...);
		}
	}
#endif // POSIT_BATCH_AVX2

	template<typename Real, typename T> inline void store_one(T* p, Real x) { *p = T(x); }
	template<typename Real, typename T> inline void store_one(const T*, Real) noexcept {}

	template<typename Real, typename F, typename... T>
	void transform_single(std::size_t n, F f, T*... x) {
		for (std::size_t i = 0; i < n; ++i) {
			[&](auto... v) { f(v...); (store_one(x + i, v.part[0]), ...); }(numbers<one_lane<Real>>(Real(x[i]))...);
		}
	}

	/// Calls f(x[i]...) for the elements i < n of some arrays, with native numbers in place of the elements, and rounds what f
	/// made of them back into the arrays. f only reads an array whose pointer is one to const. A step of gradient descent:
	///
	///   void step(std::size_t n, posit<16, 1>* weights, const posit<16, 1>* gradients, float rate) {
	///       transform(n, [=](auto& weight, const auto& gradient) { weight -= rate * gradient; }, weights, gradients);
	///   }
	///
	/// f gets several elements at a time, as one of the numbers of numbers.hpp: with + - * /, sqrt, fma, abs, min, max, exp, log
	/// and tanh, and with select(x < y, a, b) where a formula for one number has a condition. Arrays of float and double may
	/// take part. transform<double> computes in doubles where floats would do for the types.
	///
	/// Error: every operation of f rounds to the 24 bits of a float or the 53 of a double, and the result once more to the posit. As
	/// long as f does not subtract nearly equal numbers, that is the posit next to the exact value of the formula, but for few
	/// elements that get its neighbor. So a formula with several operations comes out more precise than with posit
	/// arithmetic, which rounds each of them to the posit, and different from it: in 8 to 26 percent of the weights after a
	/// step of the Adam optimizer. exp, log and tanh of a posit of 16 bits differ from the correctly rounded value for up to 13
	/// of the 65536 arguments, by one unit in the last place, and for no argument of 8 bits.
	///
	/// Safe wherever the formula is fine in floats or doubles. Not where the rounding of every operation matters: to repeat results of
	/// posit arithmetic, or to study it. A NaR stays a NaR. A number past the range of the native type becomes NaR, or zero, where
	/// posits stop at maxpos and minpos: the product of three of the largest posit<16, 2>.
	template<typename Native = void, typename F, typename... T>
	void transform(std::size_t n, F f, T*... x) {
		using Real = chosen<Native, T...>;
		static_assert(valid<Real, T...>, "transform: arrays of float, double, or posits whose values are all of the native type");
		static_assert((!std::is_const_v<T> || ...), "transform: there is no array for a result");
#if POSIT_BATCH_AVX2
		if constexpr ((has_vectors<std::remove_const_t<T>> && ...)) {
			if (posit_batch::available()) { transform_vectors<Real>(n, f, x...); return; }
		}
#endif
		transform_single<Real>(n, f, x...);
	}

	///////////////////////////////////////////////////////////////////
	///   sums

	inline constexpr std::size_t sum_block = 4096;                    // elements that are added up on their own

#if POSIT_BATCH_AVX2
	template<typename Real, typename F, typename... T>
	POSIT_AVX2 __attribute__((flatten)) double sum_vectors(std::size_t n, F f, const T*... x) {
		using Numbers = numbers<vector_lanes<Real>>;
		double total = 0.0;
		for (std::size_t first = 0; first < n; first += sum_block) {
			const std::size_t last = std::min(n, first + sum_block);
			__m256d s[4] = { _mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd() };
			for (std::size_t i = first; i < last; i += Numbers::size) {
				const std::size_t here = std::min(last - i, Numbers::size);
				Numbers term = [&](per<Numbers, T>... v) POSIT_AVX2_STEP {
					(load(v, x + i, here), ...);
					return Numbers(f(v...));
				}(per<Numbers, T>()...);
				if (here < Numbers::size) {                              // f of the zeros behind the arrays is no term
					alignas(32) Real part[Numbers::size] = {};
					std::memcpy(part, term.part, here * sizeof(Real));
					std::memcpy(term.part, part, sizeof part);
				}
				if constexpr (std::is_same_v<Real, double>) {
					s[0] = _mm256_add_pd(s[0], term.part[0]);
					s[1] = _mm256_add_pd(s[1], term.part[1]);
				}
				else for (std::size_t k = 0; k < 2; ++k) {
					s[2 * k]     = _mm256_add_pd(s[2 * k], _mm256_cvtps_pd(_mm256_castps256_ps128(term.part[k])));
					s[2 * k + 1] = _mm256_add_pd(s[2 * k + 1], _mm256_cvtps_pd(_mm256_extractf128_ps(term.part[k], 1)));
				}
			}
			alignas(32) double t[4];
			_mm256_store_pd(t, _mm256_add_pd(_mm256_add_pd(s[0], s[1]), _mm256_add_pd(s[2], s[3])));
			total += (t[0] + t[1]) + (t[2] + t[3]);
		}
		return total;
	}
#endif

	// the same additions, one after the other
	template<typename Real, typename F, typename... T>
	double sum_single(std::size_t n, F f, const T*... x) {
		using Numbers = numbers<one_lane<Real>>;
		double total = 0.0;
		for (std::size_t first = 0; first < n; first += sum_block) {
			double s[16] = {}, t[4];
			for (std::size_t i = first; i < std::min(n, first + sum_block); ++i) s[(i - first) % (64u / sizeof(Real))] += double(Numbers(f(Numbers(Real(x[i]))...)).part[0]);
			for (std::size_t k = 0; k < 4; ++k) t[k] = (s[k] + s[k + 4]) + (s[k + 8] + s[k + 12]);
			total += (t[0] + t[1]) + (t[2] + t[3]);
		}
		return total;
	}

	/// The sum of f(x[i]...) over i < n, with native numbers for the elements of the arrays as in transform(). A squared distance:
	///
	///   const double d = sum(n, [](const auto& x, const auto& y) { return (x - y) * (x - y); }, a, b);
	///
	/// Error: that of the terms, each of which is a float or a double. They are added in doubles, which loses less than a
	/// posit of 32 bits can show, unless the terms cancel to a millionth of their size. NaN if a NaR is among the terms.
	/// Safe as transform() is; for a plain sum or dot product, fused_sum() and fdp() of batch.hpp are exact and nearly as fast.
	template<typename Native = void, typename F, typename... T>
	double sum(std::size_t n, F f, const T*... x) {
		using Real = chosen<Native, T...>;
		static_assert(valid<Real, T...>, "sum: arrays of float, double, or posits whose values are all of the native type");
#if POSIT_BATCH_AVX2
		if constexpr ((has_vectors<T> && ...)) {
			if (posit_batch::available()) return sum_vectors<Real>(n, f, x...);
		}
#endif
		return sum_single<Real>(n, f, x...);
	}

	///////////////////////////////////////////////////////////////////
	///   products of matrices

	// one entry as posit_batch::matmul gives it
	template<unsigned nbits, unsigned es, typename bt>
	posit<nbits, es, bt> exact_entry(const matrix_view<posit<nbits, es, bt>>& a, const matrix_view<posit<nbits, es, bt>>& b, const posit<nbits, es, bt>* c, std::size_t i, std::size_t j, std::size_t K) {
		quire<posit<nbits, es, bt>> q;
		if (c != nullptr) q = c[j];
		for (std::size_t k = 0; k < K; ++k) q += quire_mul(a(i, k), b(k, j));
		return quire_resolve(q);
	}

	inline constexpr std::size_t matmul_block = 256;                  // terms that are added up on their own

#if POSIT_BATCH_AVX2
	static_assert(matmul_block == posit_batch::block_terms);

	// n numbers, a multiple of 8: a number less itself is zero, or NaN
	template<typename L>
	POSIT_AVX2 inline bool all_finite(const typename L::Real* x, std::size_t n) noexcept {
		typename L::V rest = L::zero();
		for (std::size_t i = 0; i < n; i += L::W) rest = L::add(rest, L::sub(L::load(x + i), L::load(x + i)));
		alignas(32) typename L::Real part[L::W];
		L::store(part, rest);
		return std::all_of(part, part + L::W, [](auto r) { return r == 0; });
	}

	// n numbers as posits. to has room for some more than n: a whole vector is one store
	template<typename L, unsigned nbits, unsigned es, typename bt>
	POSIT_AVX2 inline void round_line(const typename L::Real* s, std::size_t n, std::size_t room, posit<nbits, es, bt>* to) noexcept {
		if ((n + 7u) / 8u * 8u > room) posit_batch::encode_line(s, n, to);
		else for (std::size_t j = 0; j < n; j += 8) posit_batch::eight<nbits, es, L>::from(s + j).store(to + j);
	}

	template<typename Real, unsigned nbits, unsigned es, typename bt>
	void matmul_vectors(std::size_t rows, std::size_t columns, std::size_t K, const matrix_view<posit<nbits, es, bt>>& a, const matrix_view<posit<nbits, es, bt>>& b,
	                    const posit<nbits, es, bt>* c, posit<nbits, es, bt>* out, std::size_t out_step) {
		using namespace posit_batch;
		using Posit = posit<nbits, es, bt>;
		using L = lanes_of<Real>;
		constexpr std::size_t width = panel_width<Real>, block_rows = 16 * kernel_rows;
		const std::size_t panels = (columns + width - 1) / width, stride = panels * width, height = std::min(rows, block_rows);

		// b as panels of columns, term by term
		buffer<Real> packed(stride * K), start(stride);
		std::vector<std::ptrdiff_t> b_row(columns), b_column(K), a_row(height), a_column(K);
		std::vector<double> unused(stride);
		for (std::size_t j = 0; j < columns; ++j) b_row[j] = std::ptrdiff_t(j) * b.column_step;
		for (std::size_t k = 0; k < K; ++k) b_column[k] = std::ptrdiff_t(k) * b.row_step;
		for (std::size_t p = 0; p < panels; ++p) pack<L>(b.data, b_row.data() + p * width, std::min(columns - p * width, width), b_column.data(), K, packed.data() + p * width * K, unused.data());
		for (std::size_t j = 0; j < stride; ++j) start[j] = (c != nullptr && j < columns) ? Real(c[j]) : Real(0);

		// a in blocks of rows, decoded along the direction in which it is stored
		const bool by_columns = a.row_step == 1 && a.column_step != 1;
		for (std::size_t i = 0; i < height; ++i) a_row[i] = std::ptrdiff_t(by_columns ? i : i * K);
		for (std::size_t k = 0; k < K; ++k) a_column[k] = std::ptrdiff_t(by_columns ? k * height : k);
		buffer<Real> x(height * K), sums(height * stride);
		std::vector<Posit> line(by_columns || a.column_step == 1 ? 0u : K);
		for (std::size_t first = 0; first < rows; first += block_rows) {
			const std::size_t here = std::min(rows - first, block_rows);
			const Posit* const from = a.data + std::ptrdiff_t(first) * a.row_step;
			if (a.column_step == 1 && a.row_step == std::ptrdiff_t(K)) decode(from, here * K, x.data());
			else if (by_columns) for (std::size_t k = 0; k < K; ++k) decode(from + std::ptrdiff_t(k) * a.column_step, here, x.data() + k * height);
			else for (std::size_t i = 0; i < here; ++i) {
				const Posit* row = from + std::ptrdiff_t(i) * a.row_step;
				if (a.column_step != 1) { for (std::size_t k = 0; k < K; ++k) line[k] = row[std::ptrdiff_t(k) * a.column_step]; row = line.data(); }
				decode(row, K, x.data() + i * K);
			}
			for (std::size_t i = 0; i < here; ++i) std::memcpy(sums.data() + i * stride, start.data(), stride * sizeof(Real));
			for (std::size_t k = 0; k < K; k += block_terms) {
				for (std::size_t p = 0; p < panels; ++p) {
					multiply_panel<L>(here, std::min(K - k, block_terms), x.data(), a_row.data(), a_column.data() + k, packed.data() + (p * K + k) * width, sums.data() + p * width, stride);
				}
			}
			// the end of a line may reach into the next one, which comes after it
			for (std::size_t i = 0; i < here; ++i) round_line<L>(sums.data() + i * stride, columns, out_step == columns ? (rows - first - i) * columns : columns, out + (first + i) * out_step);
			if (all_finite<L>(sums.data(), here * stride)) continue;
			// a NaR, but zero times NaR is zero in a quire, or numbers too large for floats
			for (std::size_t i = 0; i < here; ++i) for (std::size_t j = 0; j < columns; ++j) {
				if (!std::isfinite(sums[i * stride + j])) out[(first + i) * out_step + j] = exact_entry(a, b, c, first + i, j, K);
			}
		}
	}
#endif

	// the same operations for one entry after the other
	template<typename Real, unsigned nbits, unsigned es, typename bt>
	void matmul_single(std::size_t rows, std::size_t columns, std::size_t K, const matrix_view<posit<nbits, es, bt>>& a, const matrix_view<posit<nbits, es, bt>>& b,
	                   const posit<nbits, es, bt>* c, posit<nbits, es, bt>* out, std::size_t out_step) {
		std::vector<Real> x(rows * K), y(columns * K);
		for (std::size_t i = 0; i < rows; ++i) for (std::size_t k = 0; k < K; ++k) x[i * K + k] = Real(a(i, k));
		for (std::size_t j = 0; j < columns; ++j) for (std::size_t k = 0; k < K; ++k) y[j * K + k] = Real(b(k, j));
		for (std::size_t i = 0; i < rows; ++i) for (std::size_t j = 0; j < columns; ++j) {
			Real s = c != nullptr ? Real(c[j]) : Real(0);
			for (std::size_t first = 0; first < K; first += matmul_block) {
				Real block = 0;
				for (std::size_t k = first; k < std::min(K, first + matmul_block); ++k) block = std::fma(x[i * K + k], y[j * K + k], block);
				s += block;
			}
			out[i * out_step + j] = std::isfinite(s) ? posit<nbits, es, bt>(s) : exact_entry(a, b, c, i, j, K);
		}
	}

	/// How far the sum behind a result of matmul() is off the exact one at most, relative to |c[j]| + the sum of all |a(i, k) b(k, j)|
	template<typename Posit>
	constexpr double matmul_error(std::size_t K) noexcept {
		constexpr double unit = std::is_same_v<native_for<Posit>, float> ? 0x1p-24 : 0x1p-53;
		return (double(std::min(K, matmul_block)) + double(K / matmul_block) + 3.0) * unit;
	}

	/// out(i, j) = c[j] + sum over k < K of a(i, k) b(k, j) for i < rows, j < columns. The arguments are those of posit_batch::matmul:
	/// out is stored row by row, out_step apart, and c may be null.
	///
	/// Error: a result is the posit nearest to a native sum, and matmul_error() bounds what that is off the exact one. On normally
	/// distributed numbers all results of 8 and 32 bits were the exact ones, and of 16 bits all but 0.05 to 0.4 percent, which
	/// were a neighbor, or a few units off next to zero. Where the terms cancel to a hundredth of their size or less, 13 to 60
	/// percent of the results of 16 bits differ, by up to a thousand units.
	///
	/// Safe where a sum is about as large as its terms, or its small values do not matter: in the layers of a neural network. Not
	/// for residuals, orthogonal vectors and other small differences of large sums, which are what a quire is for.
	///
	/// An entry with a NaR among its operands, or too large for a float, is the one of posit_batch::matmul.
	template<unsigned nbits, unsigned es, typename bt>
	void matmul(std::size_t rows, std::size_t columns, std::size_t K, const matrix_view<posit<nbits, es, bt>>& a, const matrix_view<posit<nbits, es, bt>>& b,
	            const posit<nbits, es, bt>* c, posit<nbits, es, bt>* out, std::size_t out_step) {
		using Posit = posit<nbits, es, bt>;
		static_assert(is_element<Posit>, "matmul: posits whose values are all doubles");
		if (rows == 0u || columns == 0u) return;
#if POSIT_BATCH_AVX2
		if constexpr (has_vectors<Posit>) {
			if (posit_batch::available()) { matmul_vectors<native_for<Posit>>(rows, columns, K, a, b, c, out, out_step); return; }
		}
#endif
		matmul_single<native_for<Posit>>(rows, columns, K, a, b, c, out, out_step);
	}

	/// out = a b for matrices stored row by row without gaps
	template<unsigned nbits, unsigned es, typename bt>
	void matmul(std::size_t rows, std::size_t columns, std::size_t K, const posit<nbits, es, bt>* a, const posit<nbits, es, bt>* b, posit<nbits, es, bt>* out) {
		using View = matrix_view<posit<nbits, es, bt>>;
		posit_approximate::matmul(rows, columns, K, View{ a, std::ptrdiff_t(K), 1 }, View{ b, std::ptrdiff_t(columns), 1 }, static_cast<const posit<nbits, es, bt>*>(nullptr), out, columns);
	}

}}} // namespace sw::universal::posit_approximate
