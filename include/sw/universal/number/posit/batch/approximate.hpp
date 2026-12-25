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
//   transform   a formula for every element of some arrays, of which only the results are rounded to posits
//   sum         the sum of a formula over all elements of some arrays
//   matmul      products of matrices of 16-bit posits, with sums in floats
//
// transform and matmul take the arguments of the functions of the same name in posit_batch, so a program changes to them by
// changing the namespace. The comment of each function says how much faster than the exact one it is, how large its error
// is, and where it is safe to use. The times are cycles of one core of an Intel Core i7-13700H with AVX2, for arrays in its
// first cache, built with gcc. The columns are the numbers of bits and of exponent bits of the posits.
//
// Posits of up to 16 bits and 2 exponent bits compute in floats, whose 24 bits are at least 10 more than those posits have,
// others in doubles. Single operations and functions such as exp are not here, as the exact ones for arrays take no longer.
//
// The results do not depend on the compiler, nor on the processor, which uses AVX2 if it has it, nor on the place of an
// element in its array: threads may share the rows and columns of a product and the elements of an array in any way.
//
// Single values need no function for the same idea: a loop that keeps its variables in doubles and converts them to
// posits where they are stored, double x(p) ... p = x, rounds as rarely. With 16 and 32 bits a step of Runge-Kutta for
// the Lorenz system is 5 times as fast that way as with unpacked<posit>, one of Newton for a stiff system 1.6 to 1.9 times.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <memory>
#include <tuple>
#include <type_traits>
#include <universal/number/posit/batch.hpp>
#include <universal/number/posit/batch/numbers.hpp>

namespace sw { namespace universal { namespace posit_approximate {

	using posit_batch::matrix_view;

	/// whether floats hold all numbers of a type, and the products of any two
	template<typename T> inline constexpr bool fits_single = std::is_same_v<T, float>;
	template<unsigned nbits, unsigned es, typename bt>
	inline constexpr bool fits_single<posit<nbits, es, bt>> = nbits <= 16u && posit_word::max_scale<nbits, es> <= 56;

	/// the native type for arrays of these types
	template<typename... T> struct native_type { using type = std::conditional_t<(fits_single<T> && ...), float, double>; };
	template<typename... T> using native_for = typename native_type<T...>::type;

	// posits whose values are all doubles, and native numbers
	template<typename T> inline constexpr bool is_element = std::is_same_v<T, float> || std::is_same_v<T, double>;
	template<unsigned nbits, unsigned es, typename bt> inline constexpr bool is_element<posit<nbits, es, bt>> = posit_word::fits_double<nbits, es>;

	///////////////////////////////////////////////////////////////////
	///   elements of arrays as native numbers, and back, rounded as T(x) does

	template<typename Real, typename T>
	POSIT_NATIVE_INLINE void load(numbers<one_lane<Real>>& x, const T* p) { x.part[0] = Real(*p); }
	template<typename Real, typename T>
	POSIT_NATIVE_INLINE void store(T* p, const numbers<one_lane<Real>>& x) { *p = T(x.part[0]); }

#if POSIT_BATCH_AVX2
	template<typename T> inline constexpr bool has_vectors = is_element<T>;
	template<unsigned nbits, unsigned es, typename bt> inline constexpr bool has_vectors<posit<nbits, es, bt>> = posit_batch::vectorizable<nbits, es, bt>;

	template<typename T>
	POSIT_AVX2_INLINE void load(numbers<vector_lanes<float>>& x, const T* p) noexcept {
		if constexpr (std::is_same_v<T, float>) { x.part[0] = _mm256_loadu_ps(p); x.part[1] = _mm256_loadu_ps(p + 8); }
		else {
			x.part[0] = posit_batch::decode_ps<T::nbits, T::es>(posit_batch::load_encodings<T::nbits>(p));
			x.part[1] = posit_batch::decode_ps<T::nbits, T::es>(posit_batch::load_encodings<T::nbits>(p + 8));
		}
	}
	template<typename T>
	POSIT_AVX2_INLINE void load(numbers<vector_lanes<double>>& x, const T* p) noexcept {
		if constexpr (std::is_same_v<T, double>) { x.part[0] = _mm256_loadu_pd(p); x.part[1] = _mm256_loadu_pd(p + 4); }
		else if constexpr (std::is_same_v<T, float>) { x.part[0] = _mm256_cvtps_pd(_mm_loadu_ps(p)); x.part[1] = _mm256_cvtps_pd(_mm_loadu_ps(p + 4)); }
		else {
			const posit_batch::eight_doubles d = posit_batch::decode_pd<T::nbits, T::es>(posit_batch::load_encodings<T::nbits>(p));
			x.part[0] = d.lo; x.part[1] = d.hi;
		}
	}
	template<typename T>
	POSIT_AVX2_INLINE void store(T* p, const numbers<vector_lanes<float>>& x) noexcept {
		if constexpr (std::is_same_v<T, float>) { _mm256_storeu_ps(p, x.part[0]); _mm256_storeu_ps(p + 8, x.part[1]); }
		else {
			posit_batch::store_encodings<T::nbits>(p, posit_batch::encode_ps<T::nbits, T::es>(x.part[0]));
			posit_batch::store_encodings<T::nbits>(p + 8, posit_batch::encode_ps<T::nbits, T::es>(x.part[1]));
		}
	}
	template<typename T>
	POSIT_AVX2_INLINE void store(T* p, const numbers<vector_lanes<double>>& x) noexcept {
		if constexpr (std::is_same_v<T, double>) { _mm256_storeu_pd(p, x.part[0]); _mm256_storeu_pd(p + 4, x.part[1]); }
		else if constexpr (std::is_same_v<T, float>) { _mm_storeu_ps(p, _mm256_cvtpd_ps(x.part[0])); _mm_storeu_ps(p + 4, _mm256_cvtpd_ps(x.part[1])); }
		else posit_batch::store_encodings<T::nbits>(p, posit_batch::encode_pd<T::nbits, T::es>(x.part[0], x.part[1]));
	}

	// the elements behind the last whole vector of an array, with zeros behind them: an array of one vector
	template<typename T>
	class last_elements {
	public:
		last_elements(T* first, std::size_t n) noexcept : array(first), bytes(n * sizeof(T)) { std::memcpy(copy, static_cast<const void*>(first), bytes); }
		T* data() noexcept { return reinterpret_cast<T*>(copy); }
		void write_back() const noexcept { std::memcpy(static_cast<void*>(array), copy, bytes); }
	private:
		alignas(16) unsigned char copy[64] = {};
		T* array;
		std::size_t bytes;
	};
#endif

	///////////////////////////////////////////////////////////////////
	///   loops over arrays

	// Numbers, once for each T
	template<typename Numbers, typename T> using per = std::enable_if_t<sizeof(T) != 0u, Numbers>;

	// where the results go, and what f returns, are tuples in the loops
	template<typename R> std::tuple<R*> as_tuple(R* r) noexcept { return { r }; }
	template<typename... R> std::tuple<R*...> as_tuple(const std::tuple<R*...>& r) noexcept { return r; }
	template<typename Numbers, typename... Y> POSIT_NATIVE_INLINE auto numbers_in(const std::tuple<Y...>& y) { return std::tuple<per<Numbers, Y>...>(y); }
	template<typename Numbers, typename Y> POSIT_NATIVE_INLINE auto numbers_in(const Y& y) { return std::tuple<Numbers>(Numbers(y)); }

	template<typename Real, typename F, typename... R, typename... T>
	void transform_single(std::size_t n, F f, std::tuple<R*...> r, const T*... x) {
		using Numbers = numbers<one_lane<Real>>;
		for (std::size_t i = 0; i < n; ++i) {
			[&](per<Numbers, T>... v) {
				(load(v, x + i), ...);
				const auto y = numbers_in<Numbers>(f(v...));
				static_assert(std::tuple_size_v<decltype(y)> == sizeof...(R), "transform: f returns a number, or a tuple with a number for each array of results");
				[&]<std::size_t... k>(std::index_sequence<k...>) { (store(std::get<k>(r) + i, std::get<k>(y)), ...); }(std::index_sequence_for<R...>{});
			}(per<Numbers, T>()...);
		}
	}

#if POSIT_BATCH_AVX2
	// The same for whole vectors. flatten puts the formula into the loop, although it is no function for AVX2. clang applies it to
	// direct calls only
	template<typename Real, typename F, typename... R, typename... T>
	POSIT_AVX2 __attribute__((flatten, noinline)) void transform_vectors(std::size_t n, F f, std::tuple<R*...> r, const T*... x) {
		using Numbers = numbers<vector_lanes<Real>>;
		for (std::size_t i = 0; i < n; i += Numbers::size) {
			[&](per<Numbers, T>... v) POSIT_AVX2_STEP __attribute__((flatten)) {
				(load(v, x + i), ...);
				const auto y = numbers_in<Numbers>(f(v...));
				[&]<std::size_t... k>(std::index_sequence<k...>) POSIT_AVX2_STEP { (store(std::get<k>(r) + i, std::get<k>(y)), ...); }(std::index_sequence_for<R...>{});
			}(per<Numbers, T>()...);
		}
	}
#endif

	/// r[i] = f(x[i]...) for i < n, where f computes in native numbers and its result is rounded, once. The arguments are those of
	/// posit_batch::transform: results is the pointer r, or a tuple of pointers if f returns a tuple, and a result may be stored where
	/// an operand was. A step of gradient descent with momentum:
	///
	///     transform(n, [=](auto w, auto v, auto g) {
	///         v = fmma(v, decay, g, rate);
	///         return std::make_tuple(w - v, v);
	///     }, std::make_tuple(w, v), w, v, g);
	///
	/// f gets numbers that stand for several elements each. They have + - * / and the assignments, unary -, sqrt, fma, fmma, abs, min
	/// and max, and select(x < y, a, b) for a condition, which the exact function has not. Constants are posits or native numbers.
	/// Native ones take less time, as others are converted again and again. Arrays of float and double may take part.
	///
	///                                                 8,0     8,1     8,2    16,1    16,2    32,2
	///     times as fast    x a + y                    1.0     0.6     0.6     1.2     1.2     1.3
	///                      sqrt(x x + y y)            1.5     1.2     1.1     1.6     1.6     2.0
	///                      (x - a) b c + d            1.3     1.3     1.3     1.7     1.7     1.8
	///                      a step of Adam             2.4     1.8     1.7     1.9     1.7     2.2
	///     cycles per element of the step              6.0     5.9     5.8     7.5     7.2      12
	///     results of the step that differ           100 %    15 %   8.6 %    26 %   7.6 %   8.4 %
	///     their largest relative error, here         0.15     1.3    0.32  0.0037  0.0008  1.7e-8
	///                      posit_batch::transform     2.2      38      41       1    0.22  4.4e-6
	///
	/// The results differ because the exact function rounds every operation to a posit, which loses more. Here a result is the posit
	/// nearest to the exact value of the formula, but for at most 1 of 1000 elements, which get its neighbor. That holds as long as f
	/// does not subtract nearly equal numbers that it has rounded before.
	///
	/// So it is for formulas of four operations or more, and with 8 bits, whose exact operations are look-ups, of ten or more like the
	/// step of Adam. Shorter ones are as fast in posit_batch::transform. Safe wherever the formula is fine in floats or doubles. Not
	/// where every rounding matters: to repeat the results of posit arithmetic, or to study it.
	///
	/// A NaR stays a NaR, and a division by zero gives one. Comparisons with a NaR are false. A number past the range of the native
	/// type becomes NaR, or zero, where posits stop at maxpos and minpos: the product of three of the largest posit<16, 2>.
	template<typename F, typename Results, typename... T>
	void transform(std::size_t n, F f, const Results& results, const T*... x) {
		std::apply([&]<typename... R>(R*... r) {
			static_assert((is_element<R> && ...) && (is_element<T> && ...), "transform: arrays of float, double, or posits whose values are all doubles");
			using Real = native_for<R..., T...>;
#if POSIT_BATCH_AVX2
			if constexpr ((has_vectors<R> && ...) && (has_vectors<T> && ...)) {
				if (posit_batch::available()) {
					constexpr std::size_t size = numbers<vector_lanes<Real>>::size;
					const std::size_t whole = n / size * size;
					if (whole > 0u) transform_vectors<Real>(whole, f, std::tuple<R*...>(r...), x...);
					if (whole < n) [&](last_elements<R>... end) {
						transform_vectors<Real>(size, f, std::tuple<R*...>(end.data()...), last_elements<const T>(x + whole, n - whole).data()...);
						(end.write_back(), ...);
					}(last_elements<R>(r + whole, n - whole)...);
					return;
				}
			}
#endif
			transform_single<Real>(n, f, std::tuple<R*...>(r...), x...);
		}, as_tuple(results));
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
			for (std::size_t i = 0; i < here; ++i) sums[i % size] += [&](per<Numbers, T>... v) { (load(v, x + first + i), ...); return double(Numbers(f(v...)).part[0]); }(per<Numbers, T>()...);
		});
	}

	/// The sum of f(x[i]...) over i < n as a double, where f computes in native numbers as in transform(). A squared distance:
	///
	///     const double d = sum(n, [](auto x, auto y) { const auto e = x - y; return e * e; }, x, y);
	///
	/// The exact way is posit_batch::transform for the terms, whose operations are all rounded to posits, and fused_sum() for their
	/// sum. Compared with it, for 200 sums of 4096 terms:
	///
	///                                                 8,0     8,1     8,2    16,1    16,2    32,2
	///     times as fast    x y, with fdp()            1.4     1.4     1.4     1.3     1.3     1.1
	///                      (x - a)^2                  2.3     2.3     2.4     2.7     2.7     3.4
	///                      w (x - y)^2                1.9     1.7     1.6     1.9     1.9     2.1
	///     cycles per term of the last one             1.9     1.8     1.9     2.7     2.7     4.4
	///     its sums that differ, as posits               0       0    12 %   0.5 %   0.5 %   0.5 %
	///     their largest relative error, here            0   5e-10   4e-10    3e-9    3e-9   5e-16
	///                      fused_sum(), a posit      0.98    0.26    0.16  0.0023  0.0006    9e-9
	///
	/// Error: that of the terms, each of which is a float or a double. They are added in doubles, which loses less than a posit of
	/// 32 bits can show, unless the terms cancel to a millionth of their size. NaN if a NaR is among the terms.
	///
	/// For terms of two operations or more, and safe as transform() is. For plain sums and products use fused_sum() and fdp() of
	/// batch.hpp, which are exact.
	template<typename F, typename... T>
	double sum(std::size_t n, F f, const T*... x) {
		static_assert((is_element<T> && ...), "sum: arrays of float, double, or posits whose values are all doubles");
		using Real = native_for<T...>;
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

	/// Whether matmul() takes these posits
	template<typename Posit> inline constexpr bool has_matmul = false;
	template<unsigned es, typename bt> inline constexpr bool has_matmul<posit<16u, es, bt>> = fits_single<posit<16u, es, bt>>;

#if POSIT_BATCH_AVX2
	// rows x columns numbers of a matrix as floats, to_step apart from row to row. Behind the last column it may write zeros, up to
	// a whole vector
	template<typename Posit>
	POSIT_AVX2 void read_matrix(const matrix_view<Posit>& from, std::size_t rows, std::size_t columns, float* to, std::size_t to_step) noexcept {
		const auto read_eight = [](const Posit* p, float* eight) POSIT_AVX2_STEP { _mm256_storeu_ps(eight, posit_batch::decode_ps<16u, Posit::es>(posit_batch::load_encodings<16u>(p))); };
		if (from.column_step == 1 && columns >= 8u) {
			for (std::size_t i = 0; i < rows; ++i) {
				for (std::size_t j = 0; j + 8u < columns; j += 8u) read_eight(&from(i, j), to + i * to_step + j);
				read_eight(&from(i, columns - 8u), to + i * to_step + columns - 8u);
			}
			return;
		}
		for (std::size_t j = 0; j < columns; j += 8u) for (std::size_t i = 0; i < rows; i += 8u) {  // up to eight rows and columns
			const std::size_t height = std::min<std::size_t>(rows - i, 8u), width = std::min<std::size_t>(columns - j, 8u);
			Posit block[64] = {};
			if (from.row_step == 1 && height == 8u && width == 8u) {
				const void* lines[8];
				for (std::size_t k = 0; k < 8u; ++k) lines[k] = &from(i, j + k);
				posit_batch::transpose_eight<16u>(lines, block, 8);
			}
			else for (std::size_t r = 0; r < height; ++r) for (std::size_t k = 0; k < width; ++k) block[8u * r + k] = from(i + r, j + k);
			for (std::size_t r = 0; r < height; ++r) read_eight(block + 8u * r, to + (i + r) * to_step + j);
		}
	}

	// n floats as posits. Writes whole vectors as long as there is room for them
	template<typename Posit>
	POSIT_AVX2 void round_line(const float* from, std::size_t n, std::size_t room, Posit* to) noexcept {
		for (std::size_t j = 0; j < n; j += 8u) {
			const __m256i eight = posit_batch::encode_ps<16u, Posit::es>(_mm256_loadu_ps(from + j));
			if (j + 8u <= room) posit_batch::store_encodings<16u>(to + j, eight);
			else { Posit part[8]; posit_batch::store_encodings<16u>(part, eight); std::copy_n(part, n - j, to + j); }
		}
	}

	// n numbers, a multiple of 8: a number less itself is zero, or NaN
	POSIT_AVX2 inline bool all_finite(const float* x, std::size_t n) noexcept {
		__m256 rest = _mm256_setzero_ps();
		for (std::size_t i = 0; i < n; i += 8u) rest = _mm256_add_ps(rest, _mm256_sub_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(x + i)));
		return _mm256_movemask_ps(_mm256_cmp_ps(rest, rest, _CMP_UNORD_Q)) == 0;
	}

	inline constexpr std::size_t panel = 16;                          // columns of a product that are computed at a time

	// sums(i, j) = before(i, j) + the sum over k < K of x(i, k) y(k, j) for R rows and a panel of columns, whose terms are side by side in y
	template<std::size_t R>
	POSIT_AVX2 void add_products(std::size_t K, const float* x, std::size_t x_step, const float* y, const float* before, std::size_t before_step, float* sums, std::size_t sums_step) noexcept {
		__m256 s[R][2];
		posit_batch::unroll<R>([&](auto i) POSIT_AVX2_STEP { s[i][0] = s[i][1] = _mm256_setzero_ps(); });
		for (std::size_t k = 0; k < K; ++k) {
			const __m256 y0 = _mm256_loadu_ps(y + panel * k), y1 = _mm256_loadu_ps(y + panel * k + 8u);
			posit_batch::unroll<R>([&](auto i) POSIT_AVX2_STEP {
				const __m256 v = _mm256_broadcast_ss(x + i * x_step + k);
				s[i][0] = _mm256_fmadd_ps(v, y0, s[i][0]);
				s[i][1] = _mm256_fmadd_ps(v, y1, s[i][1]);
			});
		}
		posit_batch::unroll<R>([&](auto i) POSIT_AVX2_STEP {
			_mm256_storeu_ps(sums + i * sums_step, _mm256_add_ps(_mm256_loadu_ps(before + i * before_step), s[i][0]));
			_mm256_storeu_ps(sums + i * sums_step + 8u, _mm256_add_ps(_mm256_loadu_ps(before + i * before_step + 8u), s[i][1]));
		});
	}

	template<typename Posit>
	void matmul_vectors(std::size_t rows, std::size_t columns, std::size_t K, const matrix_view<Posit>& a, const matrix_view<Posit>& b, const Posit* c, Posit* out, std::size_t out_step) {
		static constexpr decltype(&add_products<1>) kernels[] = { add_products<1>, add_products<2>, add_products<3>, add_products<4>, add_products<5>, add_products<6> };
		const std::size_t panels = (columns + panel - 1u) / panel, stride = panels * panel, height = std::min<std::size_t>(rows, 96u), x_step = (K + 7u) / 8u * 8u;
		const std::unique_ptr<float[]> memory(new float[stride * K + stride + height * (stride + x_step)]);
		float* const y = memory.get(), * const start = y + stride * K, * const sums = start + stride, * const x = sums + height * stride;
		for (std::size_t j = 0; j < stride; ++j) start[j] = (c != nullptr && j < columns) ? float(c[j]) : 0.0f;
		if (stride > columns) std::fill_n(y + (panels - 1u) * panel * K, panel * K, 0.0f);
		for (std::size_t p = 0; p < panels; ++p) read_matrix(matrix_view<Posit>{ &b(0, p * panel), b.row_step, b.column_step }, K, std::min(columns - p * panel, panel), y + p * panel * K, panel);

		for (std::size_t first = 0; first < rows; first += height) {
			const std::size_t here = std::min(rows - first, height);
			read_matrix(matrix_view<Posit>{ &a(first, 0), a.row_step, a.column_step }, here, K, x, x_step);
			for (std::size_t k = 0; k == 0u || k < K; k += matmul_block) for (std::size_t p = 0; p < panels; ++p) {
				const float* const before = (k == 0u ? start : sums) + p * panel;
				const std::size_t before_step = k == 0u ? 0u : stride;
				for (std::size_t i = 0, R = 0; i < here; i += R) {
					const std::size_t left = here - i;
					R = left >= 12u ? 6u : left > 6u ? (left + 1u) / 2u : left;       // no single row after full kernels
					kernels[R - 1u](std::min(K - k, matmul_block), x + i * x_step + k, x_step, y + (p * K + k) * panel, before + i * before_step, before_step, sums + i * stride + p * panel, stride);
				}
			}
			// the end of a line may reach into the next one, which comes after it
			for (std::size_t i = 0; i < here; ++i) round_line(sums + i * stride, columns, out_step == columns ? (rows - first - i) * columns : columns, out + (first + i) * out_step);
			if (all_finite(sums, here * stride)) continue;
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
		const std::unique_ptr<float[]> x(new float[rows * K]), y(new float[columns * K]);
		for (std::size_t i = 0; i < rows; ++i) for (std::size_t k = 0; k < K; ++k) x[i * K + k] = float(a(i, k));
		for (std::size_t j = 0; j < columns; ++j) for (std::size_t k = 0; k < K; ++k) y[j * K + k] = float(b(k, j));
		for (std::size_t i = 0; i < rows; ++i) for (std::size_t j = 0; j < columns; ++j) {
			float s = c != nullptr ? float(c[j]) : 0.0f;
			for (std::size_t first = 0; first < K; first += matmul_block) {
				float block = 0.0f;
				for (std::size_t k = first; k < std::min(K, first + matmul_block); ++k) block = std::fma(x[i * K + k], y[j * K + k], block);
				s += block;
			}
			if (std::isfinite(s)) out[i * out_step + j] = Posit(s);
			else out[i * out_step + j] = exact_entry(a, b, c, i, j, K);
		}
	}

	/// How far the sum behind a result of matmul() is off the exact one at most, relative to |c[j]| + the sum of all |a(i, k) b(k, j)|
	constexpr double matmul_error(std::size_t K) noexcept { return (double(std::min(K, matmul_block)) + double(K / matmul_block) + 3.0) * 0x1p-24; }

	/// out(i, j) = c[j] + sum over k < K of a(i, k) b(k, j) for i < rows, j < columns. The arguments are those of posit_batch::matmul:
	/// out is stored row by row, out_step apart, and c may be null. Only for posits of 16 bits with at most 2 exponent bits.
	/// For 8 bits the exact function computes with integers, which is faster than this, and 32 bits do not fit into floats.
	///
	///                                                                16,1                    16,2
	///     times as fast    256 x 256, K = 256                         2.1                     2.1
	///                      64 x 64, K = 64                            1.9                     1.9
	///                      16 x 16, K = 16                            1.6                     1.7
	///                      12544 x 6, K = 25                          1.3                     1.2
	///     results that differ, normally distributed numbers   up to 0.4 %             up to 0.3 %
	///     by at most, in units of the last place                        7                       4
	///     largest relative error, here                               0.02                   0.005
	///                      posit_batch::matmul                      0.008                  0.0008
	///
	/// Error: a result is the posit nearest to a sum of floats, and matmul_error() bounds what that sum is off the exact one, relative to
	/// the size of its terms. So the relative error of a result grows as its terms cancel: where they cancel to a hundredth of their
	/// size or less, up to 56 percent of the results differ, by up to 1500 units.
	///
	/// Safe where a sum is about as large as its terms, or its small values do not matter: in the layers of a neural network. Not
	/// for residuals, orthogonal vectors and other small differences of large sums, which are what a quire is for.
	///
	/// An entry with a NaR among its operands, or too large for a float, is the one of posit_batch::matmul.
	template<unsigned nbits, unsigned es, typename bt>
	void matmul(std::size_t rows, std::size_t columns, std::size_t K, const matrix_view<posit<nbits, es, bt>>& a, const matrix_view<posit<nbits, es, bt>>& b,
	            const posit<nbits, es, bt>* c, posit<nbits, es, bt>* out, std::size_t out_step) {
		using Posit = posit<nbits, es, bt>;
		static_assert(has_matmul<Posit>, "matmul: only for posits of 16 bits with at most 2 exponent bits. For all others posit_batch::matmul is as fast, and exact");
		if (rows == 0u || columns == 0u) return;
#if POSIT_BATCH_AVX2
		if constexpr (has_vectors<Posit>) {
			if (posit_batch::available()) { matmul_vectors(rows, columns, K, a, b, c, out, out_step); return; }
		}
#endif
		matmul_single(rows, columns, K, a, b, c, out, out_step);
	}

	/// out = a b for matrices stored row by row without gaps
	template<unsigned nbits, unsigned es, typename bt>
	void matmul(std::size_t rows, std::size_t columns, std::size_t K, const posit<nbits, es, bt>* a, const posit<nbits, es, bt>* b, posit<nbits, es, bt>* out) {
		using View = matrix_view<posit<nbits, es, bt>>;
		posit_approximate::matmul(rows, columns, K, View{ a, std::ptrdiff_t(K), 1 }, View{ b, std::ptrdiff_t(columns), 1 }, static_cast<const posit<nbits, es, bt>*>(nullptr), out, columns);
	}

}}} // namespace sw::universal::posit_approximate
