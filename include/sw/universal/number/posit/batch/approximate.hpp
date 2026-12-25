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
#include <universal/number/posit/batch/numbers_memory.hpp>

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
	template<unsigned nbits, unsigned es, typename bt> inline constexpr bool has_vectors<posit<nbits, es, bt>> = posit_batch::vectorizable<nbits, es, bt> && posit_native::supported<nbits, es>;

	// the elements behind the last whole vector of an array, with zeros behind them: an array of one vector
	template<typename T>
	class last_elements {
	public:
		last_elements(T* first, std::size_t n) noexcept : array(first), bytes(n * sizeof(T)) { std::memcpy(copy, static_cast<const void*>(first), bytes); }
		T* data() noexcept { return reinterpret_cast<T*>(copy); }
		void write_back() const noexcept { if constexpr (!std::is_const_v<T>) std::memcpy(static_cast<void*>(array), copy, bytes); }
	private:
		alignas(16) unsigned char copy[64] = {};
		T* array;
		std::size_t bytes;
	};

	// whole vectors. flatten puts the formula into the loop, although it is no function for AVX2. clang applies it to
	// direct calls only
	template<typename Real, typename F, typename... T>
	POSIT_AVX2 __attribute__((flatten, noinline)) void transform_vectors(std::size_t n, F f, T*... x) {
		using Numbers = numbers<vector_lanes<Real>>;
		for (std::size_t i = 0; i < n; i += Numbers::size) {
			[&](per<Numbers, T>... v) POSIT_AVX2_STEP __attribute__((flatten)) {
				(load(v, x + i), ...);
				f(v...);
				(store(x + i, v), ...);
			}(per<Numbers, T>()...);
		}
	}
#endif // POSIT_BATCH_AVX2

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
			if (posit_batch::available()) {
				constexpr std::size_t size = numbers<vector_lanes<Real>>::size;
				const std::size_t whole = n / size * size;
				if (whole > 0u) transform_vectors<Real>(whole, f, x...);
				if (whole < n) {
					[&](auto&&... last) { transform_vectors<Real>(size, f, last.data()...); (last.write_back(), ...); }(last_elements<T>(x + whole, n - whole)...);
				}
				return;
			}
		}
#endif
		transform_single<Real>(n, f, x...);
	}

	///////////////////////////////////////////////////////////////////
	///   sums

	inline constexpr std::size_t sum_block = 4096;                    // elements that are added up on their own

#if POSIT_BATCH_AVX2
	// adds the terms of whole vectors to one sum for each place in a vector
	template<typename Real, typename F, typename... T>
	POSIT_AVX2 __attribute__((flatten, noinline)) void sum_vectors(std::size_t n, double* sums, F f, const T*... x) {
		using Numbers = numbers<vector_lanes<Real>>;
		__m256d s[Numbers::size / 4u];
		for (std::size_t k = 0; k < Numbers::size / 4u; ++k) s[k] = _mm256_loadu_pd(sums + 4u * k);
		for (std::size_t i = 0; i < n; i += Numbers::size) {
			const Numbers term = [&](per<Numbers, T>... v) POSIT_AVX2_STEP __attribute__((flatten)) {
				(load(v, x + i), ...);
				return Numbers(f(v...));
			}(per<Numbers, T>()...);
			for (std::size_t k = 0; k < 2u; ++k) {
				if constexpr (std::is_same_v<Real, double>) s[k] = _mm256_add_pd(s[k], term.part[k]);
				else {
					s[2u * k]      = _mm256_add_pd(s[2u * k], _mm256_cvtps_pd(_mm256_castps256_ps128(term.part[k])));
					s[2u * k + 1u] = _mm256_add_pd(s[2u * k + 1u], _mm256_cvtps_pd(_mm256_extractf128_ps(term.part[k], 1)));
				}
			}
		}
		for (std::size_t k = 0; k < Numbers::size / 4u; ++k) _mm256_storeu_pd(sums + 4u * k, s[k]);
	}
#endif

	// blocks(first, here, sums) adds the terms of a block of elements to its sums, one for each place in a vector
	template<std::size_t size, typename F>
	double sum_of_blocks(std::size_t n, F blocks) {
		double total = 0.0;
		for (std::size_t first = 0; first < n; first += sum_block) {
			double sums[size] = {};
			blocks(first, std::min(n - first, sum_block), sums);
			for (std::size_t half = size / 2u; half > 0u; half /= 2u) for (std::size_t k = 0; k < half; ++k) sums[k] += sums[k + half];
			total += sums[0];
		}
		return total;
	}

	// the same additions, one after the other
	template<typename Real, typename F, typename... T>
	double sum_single(std::size_t n, F f, const T*... x) {
		using Numbers = numbers<one_lane<Real>>;
		constexpr std::size_t size = 64u / sizeof(Real);
		return sum_of_blocks<size>(n, [&](std::size_t first, std::size_t here, double* sums) {
			for (std::size_t i = 0; i < here; ++i) sums[i % size] += double(Numbers(f(Numbers(Real(x[first + i]))...)).part[0]);
		});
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
			constexpr std::size_t size = numbers<vector_lanes<Real>>::size;
			if (posit_batch::available()) return sum_of_blocks<size>(n, [&](std::size_t first, std::size_t here, double* sums) {
				const std::size_t whole = here / size * size;
				if (whole > 0u) sum_vectors<Real>(whole, sums, f, x + first...);
				if (whole == here) return;
				double rest[size] = {};                                     // f of the zeros behind the arrays is no term
				[&](auto&&... last) { sum_vectors<Real>(size, rest, f, last.data()...); }(last_elements<const T>(x + first + whole, here - whole)...);
				for (std::size_t k = 0; k < here - whole; ++k) sums[k] += rest[k];
			});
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

	/// Whether matmul() is a function of its own. Floats are twice as many as the doubles of the exact one for 16 bits. For 8 bits that one
	/// computes with integers, faster than floats would, and for 32 bits floats are not enough
	template<typename Posit> inline constexpr bool adds_floats = false;
	template<unsigned es, typename bt> inline constexpr bool adds_floats<posit<16u, es, bt>> = fits_single<posit<16u, es, bt>>;

#if POSIT_BATCH_AVX2
	static_assert(matmul_block == posit_batch::block_terms);

	// the values of a line, and a line of rounded values, of which a whole vector is one store if there is room for it
	template<typename Posit>
	POSIT_AVX2 inline void read_line(const Posit* from, std::size_t n, float* to) noexcept {
		std::size_t k = 0;
		for (; k + 8u <= n; k += 8u) _mm256_storeu_ps(to + k, floats_of<Posit::es>(encodings_at<16u>(from + k)));
		if (k < n) _mm256_storeu_ps(to + k, floats_of<Posit::es>(encodings_at<16u>(last_elements<const Posit>(from + k, n - k).data())));
	}
	template<typename Posit>
	POSIT_AVX2 inline void round_line(const float* from, std::size_t n, std::size_t room, Posit* to) noexcept {
		for (std::size_t j = 0; j < n; j += 8u) {
			const __m256i r = _mm256_and_si256(encodings_of<16u, Posit::es>(_mm256_loadu_ps(from + j)), _mm256_set1_epi32(0xFFFF));
			const __m128i eight = _mm_packus_epi32(_mm256_castsi256_si128(r), _mm256_extracti128_si256(r, 1));
			if (j + 8u <= room) _mm_storeu_si128(reinterpret_cast<__m128i*>(to + j), eight);
			else { alignas(16) unsigned char part[16]; _mm_store_si128(reinterpret_cast<__m128i*>(part), eight); std::memcpy(static_cast<void*>(to + j), part, (n - j) * sizeof(Posit)); }
		}
	}
	// n numbers, a multiple of 8: a number less itself is zero, or NaN
	POSIT_AVX2 inline bool all_finite(const float* x, std::size_t n) noexcept {
		__m256 rest = _mm256_setzero_ps();
		for (std::size_t i = 0; i < n; i += 8u) rest = _mm256_add_ps(rest, _mm256_sub_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(x + i)));
		return _mm256_movemask_ps(_mm256_cmp_ps(rest, rest, _CMP_UNORD_Q)) == 0;
	}

	template<typename Posit>
	void matmul_vectors(std::size_t rows, std::size_t columns, std::size_t K, const matrix_view<Posit>& a, const matrix_view<Posit>& b, const Posit* c, Posit* out, std::size_t out_step) {
		using L = posit_batch::single_lanes;
		constexpr std::size_t width = posit_batch::panel_width<float>, block_rows = 16 * posit_batch::kernel_rows;
		const std::size_t panels = (columns + width - 1) / width, stride = panels * width, height = std::min(rows, block_rows);

		// b as panels of columns, term by term
		posit_batch::buffer<float> packed(stride * K), start(stride);
		std::vector<std::ptrdiff_t> b_row(columns), b_column(K), a_row(height), a_column(K);
		std::vector<double> unused(stride);
		for (std::size_t j = 0; j < columns; ++j) b_row[j] = std::ptrdiff_t(j) * b.column_step;
		for (std::size_t k = 0; k < K; ++k) b_column[k] = std::ptrdiff_t(k) * b.row_step;
		for (std::size_t p = 0; p < panels; ++p) posit_batch::pack<L>(b.data, b_row.data() + p * width, std::min(columns - p * width, width), b_column.data(), K, packed.data() + p * width * K, unused.data());
		for (std::size_t j = 0; j < stride; ++j) start[j] = (c != nullptr && j < columns) ? float(c[j]) : 0.0f;

		// a in blocks of rows, read along the direction in which it is stored
		const bool by_columns = a.row_step == 1 && a.column_step != 1;
		for (std::size_t i = 0; i < height; ++i) a_row[i] = std::ptrdiff_t(by_columns ? i : i * K);
		for (std::size_t k = 0; k < K; ++k) a_column[k] = std::ptrdiff_t(by_columns ? k * height : k);
		posit_batch::buffer<float> x(height * K + 8u), sums(height * stride);          // reading a line writes whole vectors
		std::vector<Posit> line(by_columns || a.column_step == 1 ? 0u : K);
		for (std::size_t first = 0; first < rows; first += block_rows) {
			const std::size_t here = std::min(rows - first, block_rows);
			const Posit* const from = a.data + std::ptrdiff_t(first) * a.row_step;
			if (a.column_step == 1 && a.row_step == std::ptrdiff_t(K)) read_line(from, here * K, x.data());
			else if (by_columns) for (std::size_t k = 0; k < K; ++k) read_line(from + std::ptrdiff_t(k) * a.column_step, here, x.data() + k * height);
			else for (std::size_t i = 0; i < here; ++i) {
				const Posit* row = from + std::ptrdiff_t(i) * a.row_step;
				if (a.column_step != 1) { for (std::size_t k = 0; k < K; ++k) line[k] = row[std::ptrdiff_t(k) * a.column_step]; row = line.data(); }
				read_line(row, K, x.data() + i * K);
			}
			for (std::size_t i = 0; i < here; ++i) std::memcpy(sums.data() + i * stride, start.data(), stride * sizeof(float));
			for (std::size_t k = 0; k < K; k += matmul_block) {
				for (std::size_t p = 0; p < panels; ++p) {
					posit_batch::multiply_panel<L>(here, std::min(K - k, matmul_block), x.data(), a_row.data(), a_column.data() + k, packed.data() + (p * K + k) * width, sums.data() + p * width, stride);
				}
			}
			// the end of a line may reach into the next one, which comes after it
			for (std::size_t i = 0; i < here; ++i) round_line(sums.data() + i * stride, columns, out_step == columns ? (rows - first - i) * columns : columns, out + (first + i) * out_step);
			if (all_finite(sums.data(), here * stride)) continue;
			// a NaR, but zero times NaR is zero in a quire, or numbers too large for floats
			for (std::size_t i = 0; i < here; ++i) for (std::size_t j = 0; j < columns; ++j) {
				if (!std::isfinite(sums[i * stride + j])) out[(first + i) * out_step + j] = exact_entry(a, b, c, first + i, j, K);
			}
		}
	}
#endif

	// the same operations for one entry after the other
	template<typename Posit>
	void matmul_single(std::size_t rows, std::size_t columns, std::size_t K, const matrix_view<Posit>& a, const matrix_view<Posit>& b, const Posit* c, Posit* out, std::size_t out_step) {
		std::vector<float> x(rows * K), y(columns * K);
		for (std::size_t i = 0; i < rows; ++i) for (std::size_t k = 0; k < K; ++k) x[i * K + k] = float(a(i, k));
		for (std::size_t j = 0; j < columns; ++j) for (std::size_t k = 0; k < K; ++k) y[j * K + k] = float(b(k, j));
		for (std::size_t i = 0; i < rows; ++i) for (std::size_t j = 0; j < columns; ++j) {
			float s = c != nullptr ? float(c[j]) : 0.0f;
			for (std::size_t first = 0; first < K; first += matmul_block) {
				float block = 0.0f;
				for (std::size_t k = first; k < std::min(K, first + matmul_block); ++k) block = std::fma(x[i * K + k], y[j * K + k], block);
				s += block;
			}
			if (std::isfinite(s)) store_one(out + i * out_step + j, s);
			else out[i * out_step + j] = exact_entry(a, b, c, i, j, K);
		}
	}

	/// How far the sum behind a result of matmul() is off the exact one at most, relative to |c[j]| + the sum of all |a(i, k) b(k, j)|
	constexpr double matmul_error(std::size_t K) noexcept { return (double(std::min(K, matmul_block)) + double(K / matmul_block) + 3.0) * 0x1p-24; }

	/// out(i, j) = c[j] + sum over k < K of a(i, k) b(k, j) for i < rows, j < columns. The arguments are those of posit_batch::matmul:
	/// out is stored row by row, out_step apart, and c may be null.
	///
	/// For posits of 16 bits the sums are floats. For all others this is posit_batch::matmul: nothing faster is known.
	///
	/// Error: a result is the posit nearest to a sum of floats, and matmul_error() bounds what that is off the exact one. On
	/// normally distributed numbers 0.05 to 0.4 percent of the results were not the exact ones but a neighbor, or a few units
	/// off next to zero. Where the terms cancel to a hundredth of their size or less, up to 56 percent differ, by up to
	/// 1500 units.
	///
	/// Safe where a sum is about as large as its terms, or its small values do not matter: in the layers of a neural network. Not
	/// for residuals, orthogonal vectors and other small differences of large sums, which are what a quire is for.
	///
	/// An entry with a NaR among its operands, or too large for a float, is the one of posit_batch::matmul.
	template<unsigned nbits, unsigned es, typename bt>
	void matmul(std::size_t rows, std::size_t columns, std::size_t K, const matrix_view<posit<nbits, es, bt>>& a, const matrix_view<posit<nbits, es, bt>>& b,
	            const posit<nbits, es, bt>* c, posit<nbits, es, bt>* out, std::size_t out_step) {
		using Posit = posit<nbits, es, bt>;
		if constexpr (!adds_floats<Posit>) posit_batch::matmul(rows, columns, K, a, b, c, out, out_step);
		else {
			if (rows == 0u || columns == 0u) return;
#if POSIT_BATCH_AVX2
			if constexpr (has_vectors<Posit>) {
				if (posit_batch::available()) { matmul_vectors(rows, columns, K, a, b, c, out, out_step); return; }
			}
#endif
			matmul_single(rows, columns, K, a, b, c, out, out_step);
		}
	}

	/// out = a b for matrices stored row by row without gaps
	template<unsigned nbits, unsigned es, typename bt>
	void matmul(std::size_t rows, std::size_t columns, std::size_t K, const posit<nbits, es, bt>* a, const posit<nbits, es, bt>* b, posit<nbits, es, bt>* out) {
		using View = matrix_view<posit<nbits, es, bt>>;
		posit_approximate::matmul(rows, columns, K, View{ a, std::ptrdiff_t(K), 1 }, View{ b, std::ptrdiff_t(columns), 1 }, static_cast<const posit<nbits, es, bt>*>(nullptr), out, columns);
	}

}}} // namespace sw::universal::posit_approximate
