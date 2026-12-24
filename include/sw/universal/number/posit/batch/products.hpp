#pragma once
// products.hpp: many dot products of posits at once, each rounded once, as the quire rounds it
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// The values of a posit of at most 32 bits are floats or doubles, so a matrix product can run on the
// processor's own multiply-adders. The sum they give is not exact, but its error is bounded, and a posit
// has far fewer bits than a double: nearly always every number inside the error bound rounds to the same
// posit, which then is the correctly rounded result, the one the quire gives. Three stages settle every
// entry:
//
//   1. s, the native sum of K products, with the error bound E = (K + 4) u (|c| + max|a| sum|b|), u the
//      unit roundoff. When s - E and s + E round to the same posit, that is the result.
//   2. The few that remain are summed again with the rounding error of every operation carried along
//      (TwoSum, TwoProduct). The sum is then a pair of doubles and a bound for the rest, which is nearly
//      always 0: the pair is exact, and a tie is rounded as a tie.
//   3. What is still open, and every sum with a NaR in it, goes through the quire.
//
// So the results do not depend on the vector code being accurate, only on the bounds being right.
//
// The operands come decoded (decode()): a layer or a matrix is decoded once and then used many times.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <type_traits>
#include <universal/number/posit/batch/vector_codec.hpp>

namespace sw { namespace universal { namespace posit_batch {

#if POSIT_BATCH_AVX2

	///////////////////////////////////////////////////////////////////
	///   decoded operands

	/// n posits as floats or doubles. Returns the largest magnitude, or infinity when there is a NaR
	template<unsigned nbits, unsigned es, typename bt, typename Real>
	POSIT_AVX2 inline Real decode(const posit<nbits, es, bt>* x, std::size_t n, Real* y) noexcept {
		static_assert(vectorizable<nbits, es, bt>, "decode: this posit configuration has no vector code");
		static_assert(sizeof(*x) * 8u == nbits);
		constexpr bool single = std::is_same_v<Real, float>;
		const __m256 off_sign_ps = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
		const __m256d off_sign_pd = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFFFFFFFFFFFFFF));
		// the largest bit pattern without its sign: a NaN is above every number
		__m256i top_ps = _mm256_setzero_si256();
		__m256d top_pd = _mm256_setzero_pd(), unordered = _mm256_setzero_pd();
		alignas(32) unsigned char tail[32] = {};
		alignas(32) Real out[8];
		for (std::size_t i = 0; i < n; i += 8) {
			const bool whole = n - i >= 8;
			const void* from = x + i;
			if (!whole) { std::memcpy(tail, x + i, (n - i) * sizeof(*x)); from = tail; }
			const __m256i u = load_encodings<nbits>(from);
			Real* to = whole ? y + i : out;
			if constexpr (single) {
				const __m256 v = decode_ps<nbits, es>(u);
				_mm256_storeu_ps(to, v);
				top_ps = _mm256_max_epi32(top_ps, _mm256_castps_si256(_mm256_and_ps(v, off_sign_ps)));
			}
			else {
				const eight_doubles v = decode_pd<nbits, es>(u);
				_mm256_storeu_pd(to, v.lo);
				_mm256_storeu_pd(to + 4, v.hi);
				top_pd = _mm256_max_pd(top_pd, _mm256_max_pd(_mm256_and_pd(v.lo, off_sign_pd), _mm256_and_pd(v.hi, off_sign_pd)));
				unordered = _mm256_or_pd(unordered, _mm256_cmp_pd(v.lo, v.hi, _CMP_UNORD_Q));
			}
			if (!whole) for (std::size_t k = 0; i + k < n; ++k) y[i + k] = out[k];
		}
		if constexpr (single) _mm256_store_ps(out, _mm256_castsi256_ps(top_ps));
		else {
			if (_mm256_movemask_pd(unordered) != 0) return std::numeric_limits<Real>::infinity();
			_mm256_store_pd(out, top_pd);
		}
		Real top = 0;
		for (std::size_t k = 0; k < (single ? 8u : 4u); ++k) {
			if (!(out[k] == out[k])) return std::numeric_limits<Real>::infinity();
			if (out[k] > top) top = out[k];
		}
		return top;
	}

	/// Uninitialized memory for n elements on a cache line boundary: a vector load across two lines costs two
	template<typename T>
	class buffer {
	public:
		explicit buffer(std::size_t n) : p_(static_cast<T*>(::operator new(n * sizeof(T) + 1u, std::align_val_t(64)))) {}
		~buffer() { ::operator delete(p_, std::align_val_t(64)); }
		buffer(const buffer&) = delete;
		buffer& operator=(const buffer&) = delete;
		T* data() noexcept { return p_; }
		const T* data() const noexcept { return p_; }
		T& operator[](std::size_t i) noexcept { return p_[i]; }
		const T& operator[](std::size_t i) const noexcept { return p_[i]; }
	private:
		static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>);
		T* p_;
	};

	/// A matrix read in place: x(i, k) = data[row[i] + column[k]]. Offsets describe a matrix, its transpose,
	/// and the patches an image shows to a convolution alike
	template<typename Real>
	struct operand {
		const Real* data;
		const std::ptrdiff_t* row;
		const std::ptrdiff_t* column;
	};

	///////////////////////////////////////////////////////////////////
	///   one dot product, exactly or nearly

	/// hi + lo, off from the exact sum by at most error
	struct expansion { double hi, lo, error; };

	// s += x, and the rounding error, exactly
	inline double add_exactly(double& s, double x) noexcept {
		const double t = s + x;
		const double z = t - s;
		const double e = (s - (t - z)) + (x - z);
		s = t;
		return e;
	}

	/// A sum of products with the rounding error of every operation carried along. exact_products: every
	/// product of two values of at most 26 bits is a double, that of two 32-bit posits leaves an error
	template<bool exact_products>
	class compensated_sum {
		using L = double_lanes;
		static constexpr std::size_t lanes = L::W, unroll = 4;
	public:
		static constexpr std::size_t step = lanes * unroll;
		POSIT_AVX2_INLINE compensated_sum() noexcept { for (std::size_t v = 0; v < unroll; ++v) hi[v] = lo[v] = rest[v] = _mm256_setzero_pd(); }
		/// adds x[i] y[i] for i < step
		POSIT_AVX2_INLINE void add(const double* x, const double* y) noexcept {
			const __m256d sign = _mm256_set1_pd(-0.0);
			for (std::size_t v = 0; v < unroll; ++v) {
				const __m256d p = _mm256_loadu_pd(x + lanes * v), q = _mm256_loadu_pd(y + lanes * v);
				const __m256d product = L::mul(p, q);
				if constexpr (!exact_products) {
					const __m256d e = add_exactly<L>(lo[v], L::fms(p, q, product));
					rest[v] = _mm256_add_pd(rest[v], _mm256_andnot_pd(sign, e));
				}
				const __m256d e = add_exactly<L>(lo[v], add_exactly<L>(hi[v], product));
				rest[v] = _mm256_add_pd(rest[v], _mm256_andnot_pd(sign, e));
			}
		}
		/// c + the sum
		POSIT_AVX2_INLINE expansion total(double c) const noexcept {
			expansion sum{ c, 0.0, 0.0 };
			for (std::size_t v = 0; v < unroll; ++v) {
				alignas(32) double h[lanes], l[lanes], r[lanes];
				_mm256_store_pd(h, hi[v]); _mm256_store_pd(l, lo[v]); _mm256_store_pd(r, rest[v]);
				for (std::size_t i = 0; i < lanes; ++i) {
					sum.error += std::fabs(add_exactly(sum.lo, add_exactly(sum.hi, h[i])));
					sum.error += std::fabs(add_exactly(sum.lo, l[i])) + r[i];
				}
			}
			return sum;
		}
	private:
		__m256d hi[unroll], lo[unroll], rest[unroll];
	};

	/// c + the sum over k < K of a[a_column[k]] b[b_column[k]]
	template<bool exact_products, typename Real>
	POSIT_AVX2 inline expansion compensated_dot(const Real* a, const std::ptrdiff_t* a_column, const Real* b, const std::ptrdiff_t* b_column, std::size_t K, double c) noexcept {
		compensated_sum<exact_products> sum;
		constexpr std::size_t step = compensated_sum<exact_products>::step;
		alignas(32) double x[step], y[step];
		for (std::size_t k = 0; k < K; k += step) {
			for (std::size_t i = 0; i < step; ++i) {
				const bool inside = k + i < K;
				x[i] = inside ? double(a[a_column[k + i]]) : 0.0;
				y[i] = inside ? double(b[b_column[k + i]]) : 0.0;
			}
			sum.add(x, y);
		}
		return sum.total(c);
	}

	// x + y rounded to odd: a later rounding to fewer bits then rounds the exact sum
	inline double add_to_odd(double x, double y) noexcept {
		const double e = add_exactly(x, y);
		std::uint64_t bits = std::bit_cast<std::uint64_t>(x);
		if (e != 0.0 && (bits & 1u) == 0u) bits += ((e < 0.0) == (x < 0.0)) ? 1u : ~std::uint64_t(0);
		return std::bit_cast<double>(bits);
	}

	/// the encoding every number of the expansion's interval rounds to; false when there are two
	template<unsigned nbits, unsigned es, typename bt>
	inline bool settle(const expansion& x, posit<nbits, es, bt>& result) noexcept {
		if (!(std::fabs(x.hi) + std::fabs(x.lo) + x.error < 1.0e300)) return false;   // a NaR among the operands
		result = posit<nbits, es, bt>(add_to_odd(x.hi, x.lo));
		if (x.error == 0.0) return true;
		// the additions that formed error, and those below, round: widen by more than they lose
		const double reach = x.error * 1.0625 + std::fabs(x.lo) * 4.0e-16;
		return posit<nbits, es, bt>(add_to_odd(x.hi, x.lo - reach)) == posit<nbits, es, bt>(add_to_odd(x.hi, x.lo + reach));
	}

	/// one entry by stages 2 and 3
	template<unsigned nbits, unsigned es, typename bt, typename Real>
	inline posit<nbits, es, bt> settle_dot(const Real* a, const std::ptrdiff_t* a_column, const Real* b, const std::ptrdiff_t* b_column, std::size_t K, double c) {
		using Posit = posit<nbits, es, bt>;
		Posit result;
		if (settle(compensated_dot<(nbits <= 16u)>(a, a_column, b, b_column, K, c), result)) return result;
		quire<Posit> q;
		q = Posit(c);
		for (std::size_t k = 0; k < K; ++k) q += quire_mul(Posit(a[a_column[k]]), Posit(b[b_column[k]]));
		return quire_resolve(q);
	}

	///////////////////////////////////////////////////////////////////
	///   the kernel: rows times a panel of columns

	inline constexpr std::size_t kernel_rows = 6;                       // 6 x 2 sums, 2 columns and a row value fill the 16 registers
	template<typename Real>
	inline constexpr std::size_t panel_width = 2u * lanes_of<Real>::W;

	/// s(r, j) += the sum over k of a[r][column[k]] * b(k, j), for R rows and one panel of columns
	template<typename L, std::size_t R>
	POSIT_AVX2 inline void kernel(std::size_t K, const typename L::Real* const* a, const std::ptrdiff_t* column,
	                              const typename L::Real* b, typename L::Real* s, std::size_t stride) noexcept {
		using V = typename L::V;
		using Real = typename L::Real;
		constexpr std::size_t W = L::W;
		// written out row by row, so that every sum has its register at any optimization level
		const Real* const a0 = a[0];
		const Real* const a1 = R > 1 ? a[1] : a0;
		const Real* const a2 = R > 2 ? a[2] : a0;
		const Real* const a3 = R > 3 ? a[3] : a0;
		const Real* const a4 = R > 4 ? a[4] : a0;
		const Real* const a5 = R > 5 ? a[5] : a0;
		V s00 = L::load(s), s01 = L::load(s + W);
		V s10 = L::zero(), s11 = s10, s20 = s10, s21 = s10, s30 = s10, s31 = s10, s40 = s10, s41 = s10, s50 = s10, s51 = s10;
		if constexpr (R > 1) { s10 = L::load(s + stride); s11 = L::load(s + stride + W); }
		if constexpr (R > 2) { s20 = L::load(s + 2 * stride); s21 = L::load(s + 2 * stride + W); }
		if constexpr (R > 3) { s30 = L::load(s + 3 * stride); s31 = L::load(s + 3 * stride + W); }
		if constexpr (R > 4) { s40 = L::load(s + 4 * stride); s41 = L::load(s + 4 * stride + W); }
		if constexpr (R > 5) { s50 = L::load(s + 5 * stride); s51 = L::load(s + 5 * stride + W); }
		for (std::size_t k = 0; k < K; ++k) {
			const V b0 = L::load(b), b1 = L::load(b + W);
			b += 2 * W;
			const std::ptrdiff_t at = column[k];
			{ const V x = L::all(a0 + at); s00 = L::fma(x, b0, s00); s01 = L::fma(x, b1, s01); }
			if constexpr (R > 1) { const V x = L::all(a1 + at); s10 = L::fma(x, b0, s10); s11 = L::fma(x, b1, s11); }
			if constexpr (R > 2) { const V x = L::all(a2 + at); s20 = L::fma(x, b0, s20); s21 = L::fma(x, b1, s21); }
			if constexpr (R > 3) { const V x = L::all(a3 + at); s30 = L::fma(x, b0, s30); s31 = L::fma(x, b1, s31); }
			if constexpr (R > 4) { const V x = L::all(a4 + at); s40 = L::fma(x, b0, s40); s41 = L::fma(x, b1, s41); }
			if constexpr (R > 5) { const V x = L::all(a5 + at); s50 = L::fma(x, b0, s50); s51 = L::fma(x, b1, s51); }
		}
		L::store(s, s00); L::store(s + W, s01);
		if constexpr (R > 1) { L::store(s + stride, s10); L::store(s + stride + W, s11); }
		if constexpr (R > 2) { L::store(s + 2 * stride, s20); L::store(s + 2 * stride + W, s21); }
		if constexpr (R > 3) { L::store(s + 3 * stride, s30); L::store(s + 3 * stride + W, s31); }
		if constexpr (R > 4) { L::store(s + 4 * stride, s40); L::store(s + 4 * stride + W, s41); }
		if constexpr (R > 5) { L::store(s + 5 * stride, s50); L::store(s + 5 * stride + W, s51); }
	}
	template<typename L>
	inline void kernel(std::size_t rows, std::size_t K, const typename L::Real* const* a, const std::ptrdiff_t* column,
	                   const typename L::Real* b, typename L::Real* s, std::size_t stride) noexcept {
		switch (rows) {
		case 1: kernel<L, 1>(K, a, column, b, s, stride); break;
		case 2: kernel<L, 2>(K, a, column, b, s, stride); break;
		case 3: kernel<L, 3>(K, a, column, b, s, stride); break;
		case 4: kernel<L, 4>(K, a, column, b, s, stride); break;
		case 5: kernel<L, 5>(K, a, column, b, s, stride); break;
		default: kernel<L, 6>(K, a, column, b, s, stride); break;
		}
	}

	/// how many rows the kernel takes next. A few rows cost as much as four, so the last ones go in two halves
	constexpr std::size_t next_rows(std::size_t left) noexcept {
		return left >= 2 * kernel_rows ? kernel_rows : left > kernel_rows ? (left + 1) / 2 : left;
	}

	/// Stage 1 for one row: the encodings of n sums s with error bounds e, eight at a time, n rounded up
	/// to a multiple of 8. Bit j of open is set for an entry the bound does not settle
	template<unsigned nbits, unsigned es, typename Real>
	POSIT_AVX2 inline void round_row(const Real* s, const Real* e, std::size_t n, void* encodings, std::uint8_t* open) noexcept {
		constexpr std::size_t bytes = nbits / 8u;
		for (std::size_t j = 0; j < n; j += 8) {
			__m256i below, above;
			unsigned finite;
			if constexpr (std::is_same_v<Real, float>) {
				const __m256 v = _mm256_loadu_ps(s + j), r = _mm256_loadu_ps(e + j);
				const __m256 top = _mm256_add_ps(v, r);
				below = encode_ps<nbits, es>(_mm256_sub_ps(v, r));
				above = encode_ps<nbits, es>(top);
				finite = unsigned(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_sub_ps(top, top), _mm256_setzero_ps(), _CMP_EQ_OQ)));
			}
			else {
				const __m256d v0 = _mm256_loadu_pd(s + j), v1 = _mm256_loadu_pd(s + j + 4);
				const __m256d r0 = _mm256_loadu_pd(e + j), r1 = _mm256_loadu_pd(e + j + 4);
				const __m256d t0 = _mm256_add_pd(v0, r0), t1 = _mm256_add_pd(v1, r1);
				below = encode_pd<nbits, es>(_mm256_sub_pd(v0, r0), _mm256_sub_pd(v1, r1));
				above = encode_pd<nbits, es>(t0, t1);
				finite = unsigned(_mm256_movemask_pd(_mm256_cmp_pd(_mm256_sub_pd(t0, t0), _mm256_setzero_pd(), _CMP_EQ_OQ)))
				       | unsigned(_mm256_movemask_pd(_mm256_cmp_pd(_mm256_sub_pd(t1, t1), _mm256_setzero_pd(), _CMP_EQ_OQ))) << 4;
			}
			const unsigned same = unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(below, above))));
			open[j / 8] = std::uint8_t(~(same & finite));
			store_encodings<nbits>(static_cast<unsigned char*>(encodings) + j * bytes, below);
		}
	}

	/// Columns data[row[j] + column[k]], j < here, of an operand side by side for the kernel, term by term, with
	/// zeros up to a whole panel. weight[j] = the sum of the magnitudes of column j, rounded up
	template<typename L>
	POSIT_AVX2 inline void pack(const typename L::Real* data, const std::ptrdiff_t* row, std::size_t here, const std::ptrdiff_t* column, std::size_t K,
	                            typename L::Real* to, typename L::Real* weight) noexcept {
		using Real = typename L::Real;
		constexpr std::size_t width = panel_width<Real>;
		double sum[width] = {};
		std::size_t k = 0;
		const auto one = [&](std::size_t term) {
			for (std::size_t j = 0; j < width; ++j) {
				const Real x = j < here ? data[row[j] + column[term]] : Real(0);
				to[term * width + j] = x;
				sum[j] += std::fabs(double(x));
			}
		};
		if constexpr (std::is_same_v<Real, double>) {
			const __m256d sign = _mm256_set1_pd(-0.0);
			__m256d s0 = _mm256_setzero_pd(), s1 = s0;
			const auto store = [&](std::size_t term, __m256d x0, __m256d x1) POSIT_AVX2 {
				_mm256_storeu_pd(to + term * width, x0);
				_mm256_storeu_pd(to + term * width + 4, x1);
				s0 = _mm256_add_pd(s0, _mm256_andnot_pd(sign, x0));
				s1 = _mm256_add_pd(s1, _mm256_andnot_pd(sign, x1));
			};
			bool neighbors = here == width;
			for (std::size_t j = 1; j < here; ++j) neighbors = neighbors && row[j] == row[0] + std::ptrdiff_t(j);
			if (neighbors) {                                     // a transposed matrix: whole rows of the panel
				for (const double* from = data + row[0]; k < K; ++k) store(k, _mm256_loadu_pd(from + column[k]), _mm256_loadu_pd(from + column[k] + 4));
			}
			else {
				const auto four = [&](std::size_t first, std::ptrdiff_t at, __m256d* x) POSIT_AVX2 {      // four terms of four columns, transposed
					__m256d r[4];
					for (std::size_t j = 0; j < 4; ++j) r[j] = (first + j < here) ? _mm256_loadu_pd(data + row[first + j] + at) : _mm256_setzero_pd();
					const __m256d a = _mm256_unpacklo_pd(r[0], r[1]), b = _mm256_unpackhi_pd(r[0], r[1]);
					const __m256d c = _mm256_unpacklo_pd(r[2], r[3]), d = _mm256_unpackhi_pd(r[2], r[3]);
					x[0] = _mm256_permute2f128_pd(a, c, 0x20); x[1] = _mm256_permute2f128_pd(b, d, 0x20);
					x[2] = _mm256_permute2f128_pd(a, c, 0x31); x[3] = _mm256_permute2f128_pd(b, d, 0x31);
				};
				while (k + 4 <= K) {
					const std::ptrdiff_t at = column[k];
					if (column[k + 1] != at + 1 || column[k + 2] != at + 2 || column[k + 3] != at + 3) { one(k++); continue; }
					__m256d x0[4], x1[4];
					four(0, at, x0);
					four(4, at, x1);
					for (std::size_t i = 0; i < 4; ++i) store(k + i, x0[i], x1[i]);
					k += 4;
				}
			}
			double part[width];
			_mm256_storeu_pd(part, s0);
			_mm256_storeu_pd(part + 4, s1);
			for (std::size_t j = 0; j < width; ++j) sum[j] += part[j];
		}
		for (; k < K; ++k) one(k);
		// the sum itself is good to K units of 2^-53
		for (std::size_t j = 0; j < width; ++j) weight[j] = Real(sum[j] * (1.0 + 1.0e-6));
	}

	///////////////////////////////////////////////////////////////////
	///   many dot products

	/// s(i, j) += the sum over k < K of a(row[i], column[k]) b(k, j) for all rows and one packed panel
	template<typename L>
	inline void multiply_panel(std::size_t rows, std::size_t K, const typename L::Real* a, const std::ptrdiff_t* row, const std::ptrdiff_t* column,
	                           const typename L::Real* packed, typename L::Real* sums, std::size_t stride) noexcept {
		for (std::size_t i = 0, R = 0; i < rows; i += R) {
			R = next_rows(rows - i);
			const typename L::Real* at[kernel_rows];
			for (std::size_t r = 0; r < R; ++r) at[r] = a + row[i + r];
			kernel<L>(R, K, at, column, packed, sums + i * stride, stride);
		}
	}

	/// The encodings of one row of sums, eight at a time: stage 1 for all, and settle(j) for those it leaves open.
	/// out(j) = out[j * out_column]
	template<unsigned nbits, unsigned es, typename bt, typename Real, typename Settle>
	inline std::size_t finish_row(const Real* sums, const Real* bound, std::size_t columns, posit<nbits, es, bt>* encodings, std::uint8_t* open,
	                              posit<nbits, es, bt>* out, std::ptrdiff_t out_column, Settle&& settle) {
		using Posit = posit<nbits, es, bt>;
		std::size_t settled = 0;
		round_row<nbits, es>(sums, bound, columns, encodings, open);
		for (std::size_t j8 = 0; j8 * 8 < columns; ++j8) {
			for (unsigned bits = open[j8]; bits != 0u; bits &= bits - 1u) {
				const std::size_t j = 8 * j8 + std::size_t(std::countr_zero(bits));
				if (j >= columns) break;
				encodings[j] = settle(j);
				++settled;
			}
		}
		if (out_column == 1) std::memcpy(static_cast<void*>(out), encodings, columns * sizeof(Posit));
		else for (std::size_t j = 0; j < columns; ++j) out[std::ptrdiff_t(j) * out_column] = encodings[j];
		return settled;
	}

	/// how many entries each stage settled, for tests and tuning
	struct statistics { std::uint64_t entries = 0, compensated = 0; };

	/// The operand b of  out(i, j) = c(j) + sum over k < K of a(i, k) b(j, k),  j < columns, every entry rounded
	/// once, packed for the kernel. Stages 2 and 3 read b again, so it has to outlive this object
	template<unsigned nbits, unsigned es, typename bt, typename Real>
	class products {
	public:
		using Posit = posit<nbits, es, bt>;
		static_assert(vectorizable<nbits, es, bt>, "products: this posit configuration has no vector code");
		static constexpr std::size_t width = panel_width<Real>;

		/// c: one value per column, or none
		products(const operand<Real>& b, std::size_t columns, std::size_t K, const Real* c = nullptr)
			: b_(b), columns_(columns), K_(K), c_(c), panels_((columns + width - 1) / width), packed_(panels_ * width * K), weight_(panels_ * width) {
			for (std::size_t p = 0; p < panels_; ++p) {
				const std::size_t here = (columns - p * width < width) ? columns - p * width : width;
				pack<lanes_of<Real>>(b.data, b.row + p * width, here, b.column, K, packed_.data() + p * width * K, weight_.data() + p * width);
			}
		}

		/// the entries of rows first .. last - 1. largest: a bound for |a|, infinity when a holds a NaR.
		/// out(i, j) = out[out_row[i] + j * out_column]
		void run(const operand<Real>& a, Real largest, std::size_t first, std::size_t last,
		         Posit* out, const std::ptrdiff_t* out_row, std::ptrdiff_t out_column, statistics* count = nullptr) const {
			using L = lanes_of<Real>;
			constexpr std::size_t block_rows = 16 * kernel_rows, block_terms = 256;
			const std::size_t stride = panels_ * width;
			buffer<Real> sums(block_rows * stride), start(stride), bound(stride);
			buffer<Posit> encodings(stride);
			buffer<std::uint8_t> open(stride / 8 + 1);
			// E of stage 1. The factor covers the rounding of E, of s - E and of s + E
			for (std::size_t j = 0; j < stride; ++j) {
				start[j] = (c_ != nullptr && j < columns_) ? c_[j] : Real(0);
				bound[j] = Real((double(K_) + 4.0) * double(L::unit) * 1.00001 * (double(largest) * double(weight_[j]) + std::fabs(double(start[j]))));
			}
			for (std::size_t i0 = first; i0 < last; i0 += block_rows) {
				const std::size_t rows = (last - i0 < block_rows) ? last - i0 : block_rows;
				for (std::size_t i = 0; i < rows; ++i) std::memcpy(sums.data() + i * stride, start.data(), stride * sizeof(Real));
				for (std::size_t k0 = 0; k0 < K_; k0 += block_terms) {
					const std::size_t terms = (K_ - k0 < block_terms) ? K_ - k0 : block_terms;
					for (std::size_t p = 0; p < panels_; ++p) {
						multiply_panel<L>(rows, terms, a.data, a.row + i0, a.column + k0, packed_.data() + (p * K_ + k0) * width, sums.data() + p * width, stride);
					}
				}
				for (std::size_t i = 0; i < rows; ++i) {
					const std::size_t settled = finish_row(sums.data() + i * stride, bound.data(), columns_, encodings.data(), open.data(), out + out_row[i0 + i], out_column,
						[&](std::size_t j) { return settle_dot<nbits, es, bt>(a.data + a.row[i0 + i], a.column, b_.data + b_.row[j], b_.column, K_, double(start[j])); });
					if (count != nullptr) count->compensated += settled;
				}
				if (count != nullptr) count->entries += rows * columns_;
			}
		}

	private:
		operand<Real> b_;
		std::size_t columns_, K_;
		const Real* c_;
		std::size_t panels_;
		buffer<Real> packed_;         // panels of width columns, k by k
		buffer<Real> weight_;         // the sum of |b(j, k)| over k, rounded up
	};

	/// The same products for few entries with many terms, such as the gradient of a small kernel over all pixels
	/// of a batch: the terms come in portions, which are packed one after the other and stay in the cache. Every
	/// thread has its own portions and its own object, and merge() joins them
	template<unsigned nbits, unsigned es, typename bt>
	class product_sums {
		using L = double_lanes;
	public:
		using Posit = posit<nbits, es, bt>;
		static_assert(vectorizable<nbits, es, bt>, "product_sums: this posit configuration has no vector code");
		static constexpr std::size_t width = panel_width<double>;

		product_sums(std::size_t rows, std::size_t columns)
			: rows_(rows), columns_(columns), stride_((columns + width - 1) / width * width), sums_(rows * stride_), weight_(stride_), packed_(block_terms * width) {
			for (std::size_t i = 0; i < rows * stride_; ++i) sums_[i] = 0.0;
			for (std::size_t j = 0; j < stride_; ++j) weight_[j] = 0.0;
		}

		/// s(i, j) += sum over k < K of a(i, k) b(j, k). largest: a bound for |a|, infinity when a holds a NaR
		void add(const operand<double>& a, double largest, const operand<double>& b, std::size_t K) noexcept {
			for (std::size_t k0 = 0; k0 < K; k0 += block_terms) {
				const std::size_t terms = (K - k0 < block_terms) ? K - k0 : block_terms;
				for (std::size_t j = 0; j < columns_; j += width) {
					double weight[width];
					pack<L>(b.data, b.row + j, (columns_ - j < width) ? columns_ - j : width, b.column + k0, terms, packed_.data(), weight);
					for (std::size_t v = 0; v < width; ++v) weight_[j + v] += largest * weight[v];
					multiply_panel<L>(rows_, terms, a.data, a.row, a.column + k0, packed_.data(), sums_.data() + j, stride_);
				}
			}
			roundings_ += double(K);
		}

		POSIT_AVX2 void merge(const product_sums& other) noexcept {
			for (std::size_t i = 0; i < rows_ * stride_; i += 4) _mm256_storeu_pd(&sums_[i], _mm256_add_pd(_mm256_loadu_pd(&sums_[i]), _mm256_loadu_pd(&other.sums_[i])));
			for (std::size_t j = 0; j < stride_; ++j) weight_[j] += other.weight_[j];
			roundings_ += other.roundings_ + 1.0;
		}

		/// out(i, j) = out[out_row[i] + j * out_column]. settle(i, j) computes an entry that the error bound leaves
		/// open, from all its terms: see exact_sum in dot.hpp
		template<typename Settle>
		void round(Posit* out, const std::ptrdiff_t* out_row, std::ptrdiff_t out_column, Settle&& settle) const {
			buffer<double> bound(stride_);
			buffer<Posit> encodings(stride_);
			buffer<std::uint8_t> open(stride_ / 8 + 1);
			for (std::size_t j = 0; j < stride_; ++j) bound[j] = (roundings_ + 4.0) * L::unit * 1.00001 * weight_[j];
			for (std::size_t i = 0; i < rows_; ++i) {
				finish_row(sums_.data() + i * stride_, bound.data(), columns_, encodings.data(), open.data(), out + out_row[i], out_column,
					[&](std::size_t j) { return settle(i, j); });
			}
		}

	private:
		static constexpr std::size_t block_terms = 256;
		std::size_t rows_, columns_, stride_;
		buffer<double> sums_;
		buffer<double> weight_;       // a bound for the sum of |a(i, k) b(j, k)| over all k so far
		buffer<double> packed_;
		double roundings_ = 0.0;      // the longest chain of additions behind an entry
	};

#endif // POSIT_BATCH_AVX2

}}} // namespace sw::universal::posit_batch
