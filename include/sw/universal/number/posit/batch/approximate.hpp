#pragma once
// approximate.hpp: loops over arrays of posits that round less often than posit arithmetic does
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// The functions of batch.hpp give the results of the scalar operators and of the quire, bit for bit. Those of
// this file do not, so it has to be included on its own, and everything is in namespace sw::universal::posit_approximate:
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

	// posits whose values are all doubles, and native numbers
	template<typename T> inline constexpr bool is_element = std::is_same_v<T, float> || std::is_same_v<T, double>;
	template<unsigned nbits, unsigned es, typename bt> inline constexpr bool is_element<posit<nbits, es, bt>> = posit_word::fits_double<nbits, es>;

	///////////////////////////////////////////////////////////////////
	///   loops over arrays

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
			[&](auto... v) __attribute__((target("avx2,fma"), always_inline)) {
				(load(v, x + i, here), ...);
				f(v...);
				(store(x + i, v, here), ...);
			}(std::conditional_t<sizeof(T) != 0u, Numbers, T>()...);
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
	/// made of them back into the arrays. Pointers to const are arrays that f only reads. A step of gradient descent:
	///
	///   const float rate(0.01f);
	///   transform(n, [=](auto& weight, const auto& gradient) { weight -= rate * gradient; }, weights, std::as_const(gradients));
	template<typename F, typename... T>
	void transform(std::size_t n, F f, T*... x) {
		static_assert((is_element<std::remove_const_t<T>> && ...), "transform: arrays of float, double, or posits that are doubles");
		using Real = native_for<T...>;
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
				Numbers term = [&](auto... v) __attribute__((target("avx2,fma"), always_inline)) {
					(load(v, x + i, here), ...);
					return Numbers(f(v...));
				}(std::conditional_t<sizeof(T) != 0u, Numbers, T>()...);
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
		constexpr std::size_t lanes = 64u / sizeof(Real), quarter = lanes / 4u;
		double total = 0.0;
		for (std::size_t first = 0; first < n; first += sum_block) {
			const std::size_t last = std::min(n, first + sum_block);
			double s[lanes] = {}, t[4] = {};
			for (std::size_t i = first; i < last; ++i) {
				using Numbers = numbers<one_lane<Real>>;
				s[(i - first) % lanes] += double(Numbers(f(Numbers(Real(x[i]))...)).part[0]);
			}
			for (std::size_t k = 0; k < 4; ++k) t[k] = quarter == 2u ? s[k] + s[k + 4] : (s[k] + s[k + 4]) + (s[(k + 8) % lanes] + s[(k + 12) % lanes]);
			total += (t[0] + t[1]) + (t[2] + t[3]);
		}
		return total;
	}

	/// The sum of f(x[i]...) over i < n, with native numbers for the elements of the arrays. The terms are added as doubles
	template<typename F, typename... T>
	double sum(std::size_t n, F f, const T*... x) {
		static_assert((is_element<T> && ...), "sum: arrays of float, double, or posits that are doubles");
		using Real = native_for<T...>;
#if POSIT_BATCH_AVX2
		if constexpr ((has_vectors<T> && ...)) {
			if (posit_batch::available()) return sum_vectors<Real>(n, f, x...);
		}
#endif
		return sum_single<Real>(n, f, x...);
	}

	///////////////////////////////////////////////////////////////////
	///   products of matrices

	// one entry, exactly: what matmul() of batch.hpp gives
	template<unsigned nbits, unsigned es, typename bt>
	posit<nbits, es, bt> exact_entry(const posit<nbits, es, bt>* a, std::ptrdiff_t a_step, const posit<nbits, es, bt>* b, std::ptrdiff_t b_step, std::size_t K, const posit<nbits, es, bt>* c) {
		quire<posit<nbits, es, bt>> q;
		if (c != nullptr) q = *c;
		for (std::size_t k = 0; k < K; ++k) q += quire_mul(a[std::ptrdiff_t(k) * a_step], b[std::ptrdiff_t(k) * b_step]);
		return quire_resolve(q);
	}

	inline constexpr std::size_t matmul_block = 256;                  // terms that are added up on their own

#if POSIT_BATCH_AVX2
	static_assert(matmul_block == posit_batch::block_terms);

	template<typename Real>
	POSIT_AVX2 inline bool all_finite(const Real* x, std::size_t n) noexcept {
		bool finite = true;
		for (std::size_t i = 0; i < n; ++i) finite &= x[i] - x[i] == Real(0);
		return finite;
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
			if (by_columns) for (std::size_t k = 0; k < K; ++k) decode(from + std::ptrdiff_t(k) * a.column_step, here, x.data() + k * height);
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
			for (std::size_t i = 0; i < here; ++i) encode_line(sums.data() + i * stride, columns, out + (first + i) * out_step);
			if (all_finite(sums.data(), here * stride)) continue;
			// a NaR, but zero times NaR is zero in a quire, or numbers too large for floats
			for (std::size_t i = 0; i < here; ++i) for (std::size_t j = 0; j < columns; ++j) {
				if (!std::isfinite(sums[i * stride + j])) out[(first + i) * out_step + j] = exact_entry(from + std::ptrdiff_t(i) * a.row_step, a.column_step, b.data + b_row[j], b.row_step, K, c != nullptr ? c + j : nullptr);
			}
		}
	}
#endif

	// the same operations for one entry after the other
	template<typename Real, unsigned nbits, unsigned es, typename bt>
	void matmul_single(std::size_t rows, std::size_t columns, std::size_t K, const matrix_view<posit<nbits, es, bt>>& a, const matrix_view<posit<nbits, es, bt>>& b,
	                   const posit<nbits, es, bt>* c, posit<nbits, es, bt>* out, std::size_t out_step) {
		std::vector<Real> row(K), column(K);
		for (std::size_t j = 0; j < columns; ++j) {
			for (std::size_t k = 0; k < K; ++k) column[k] = Real(b(k, j));
			for (std::size_t i = 0; i < rows; ++i) {
				for (std::size_t k = 0; k < K; ++k) row[k] = Real(a(i, k));
				Real s = c != nullptr ? Real(c[j]) : Real(0);
				for (std::size_t first = 0; first < K; first += matmul_block) {
					Real block = 0;
					for (std::size_t k = first; k < std::min(K, first + matmul_block); ++k) block = std::fma(row[k], column[k], block);
					s += block;
				}
				out[i * out_step + j] = std::isfinite(s) ? posit<nbits, es, bt>(s) : exact_entry(&a(i, 0), a.column_step, &b(0, j), b.row_step, K, c != nullptr ? c + j : nullptr);
			}
		}
	}

	/// out(i, j) = c[j] + sum over k < K of a(i, k) b(k, j) for i < rows, j < columns, like posit_batch::matmul, but from a
	/// native sum
	template<unsigned nbits, unsigned es, typename bt>
	void matmul(std::size_t rows, std::size_t columns, std::size_t K, const matrix_view<posit<nbits, es, bt>>& a, const matrix_view<posit<nbits, es, bt>>& b,
	            const posit<nbits, es, bt>* c, posit<nbits, es, bt>* out, std::size_t out_step) {
		using Posit = posit<nbits, es, bt>;
		static_assert(is_element<Posit>, "matmul: posits whose values are doubles");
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
		matmul(rows, columns, K, View{ a, std::ptrdiff_t(K), 1 }, View{ b, std::ptrdiff_t(columns), 1 }, static_cast<const posit<nbits, es, bt>*>(nullptr), out, columns);
	}

}}} // namespace sw::universal::posit_approximate
