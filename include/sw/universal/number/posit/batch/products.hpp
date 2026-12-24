#pragma once
// products.hpp: many dot products of posits at once, each rounded once, as the quire rounds it
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// The values of a posit of at most 32 bits are floats or doubles, so a matrix product can run on the
// processor's own multiply-adders. What they sum is often exact, and else the error is bounded:
//
//   0. Every value of an array is a multiple of a power of two, its unit (extent_of()). When the largest
//      possible sum and the unit of the products are less than 53 bits apart, no native operation rounds,
//      and the sum's rounding to a posit is the result. For 8 bits that holds for nearly all data.
//   1. Otherwise s, the native sum of K products, has the error bound E = n u (|c| + max|a| sum|b|), u the
//      unit roundoff and n the longest chain of additions. A posit has far fewer bits than a double: when
//      s - E and s + E round to the same posit, that is the result.
//   2. The few entries that remain are summed again with the rounding error of every operation carried along
//      (TwoSum, TwoProduct). The sum is then a pair of doubles and a bound for the rest, which is nearly
//      always 0: the pair is exact, and a tie is rounded as a tie.
//   3. What is still open, and every sum with a NaR in it, goes through the quire.
//
// So the results do not depend on the vector code being accurate, only on the bounds being right.
//
// Three shapes of the same sum c + a b:
//   products        b is packed once, for many rows of a: a convolution with many output channels
//   multiply        b is packed block by block in the cache, for one use: a product of matrices
//   line_products   b is an image that is read in place, for all pixels of a line together
// and product_sums, for few entries with many terms that come in portions.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>
#include <universal/number/posit/batch/sparse.hpp>
#include <universal/number/posit/batch/vector_codec.hpp>

namespace sw { namespace universal { namespace posit_batch {

#if POSIT_BATCH_AVX2

	///////////////////////////////////////////////////////////////////
	///   operands

	/// The range of an array of posits
	struct extent {
		double largest = 0.0;                                      // the largest magnitude, infinity when there is a NaR
		double unit = std::numeric_limits<double>::infinity();     // a power of two that every value is a multiple of
	};
	// top = max(top, w), and infinity from the first NaN on
	inline void raise(double& top, double w) noexcept { if (!(w <= top)) top = w == w ? w : std::numeric_limits<double>::infinity(); }
	inline extent join(const extent& a, const extent& b) noexcept { return { std::max(a.largest, b.largest), std::min(a.unit, b.unit) }; }

	/// The distance between neighbours at a positive encoding. This value and all larger ones are multiples of it:
	/// toward larger magnitudes a posit loses fraction bits, but its scale grows at least as fast
	template<unsigned nbits, unsigned es>
	inline double unit_at(std::uint32_t code) noexcept {
		const std::uint32_t y = code << (33u - nbits);             // without the sign
		const int run = (y >> 31) != 0u ? std::countl_one(y) : std::countl_zero(y);
		const int rest = int(nbits) - 2 - run;                     // bits after the regime: exponent, then fraction
		posit<nbits, es> p;
		p.setbits(code);
		return std::ldexp(1.0, std::ilogb(double(p)) - (rest > int(es) ? rest - int(es) : 0));
	}

	/// the range of n posits, from the smallest and the largest encoding of their magnitudes
	template<unsigned nbits, unsigned es, typename bt>
	POSIT_AVX2 inline extent extent_of(const posit<nbits, es, bt>* x, std::size_t n) noexcept {
		static_assert(vectorizable<nbits, es, bt>, "extent_of: this posit configuration has no vector code");
		using Code = std::conditional_t<nbits == 8u, std::uint8_t, std::conditional_t<nbits == 16u, std::uint16_t, std::uint32_t>>;
		static_assert(sizeof(*x) == sizeof(Code));
		constexpr std::size_t step = 32u / sizeof(Code);
		__m256i top = _mm256_setzero_si256(), low = _mm256_set1_epi32(-1);
		alignas(32) Code part[step] = {};
		for (std::size_t i = 0; i < n; i += step) {
			const void* from = x + i;
			if (n - i < step) { std::memcpy(part, x + i, (n - i) * sizeof(Code)); from = part; }
			const __m256i u = _mm256_loadu_si256(static_cast<const __m256i*>(from));
			// a zero, less one, is the largest number
			if constexpr (nbits == 8u) {
				const __m256i m = _mm256_abs_epi8(u);
				top = _mm256_max_epu8(top, m); low = _mm256_min_epu8(low, _mm256_sub_epi8(m, _mm256_set1_epi8(1)));
			}
			else if constexpr (nbits == 16u) {
				const __m256i m = _mm256_abs_epi16(u);
				top = _mm256_max_epu16(top, m); low = _mm256_min_epu16(low, _mm256_sub_epi16(m, _mm256_set1_epi16(1)));
			}
			else {
				const __m256i m = _mm256_abs_epi32(u);
				top = _mm256_max_epu32(top, m); low = _mm256_min_epu32(low, _mm256_sub_epi32(m, _mm256_set1_epi32(1)));
			}
		}
		_mm256_store_si256(reinterpret_cast<__m256i*>(part), top);
		const std::uint32_t largest = *std::max_element(part, part + step);
		_mm256_store_si256(reinterpret_cast<__m256i*>(part), low);
		const std::uint32_t smallest = std::uint32_t(*std::min_element(part, part + step)) + 1u;
		extent range;
		if (largest == 0u) return range;
		if (largest > posit_word::maxpos<nbits>) range.largest = std::numeric_limits<double>::infinity();
		else {
			posit<nbits, es, bt> p;
			p.setbits(largest);
			range.largest = double(p);
		}
		range.unit = unit_at<nbits, es>(std::min(smallest, std::uint32_t(posit_word::maxpos<nbits>)));
		return range;
	}

	/// whether every sum of magnitude up to reach, of multiples of unit, is a Real. Never with a NaR, which makes
	/// reach infinite: the unit of zeros is infinite, too, and in a quire zero times NaR is zero
	template<typename Real>
	constexpr bool exact(double reach, double unit) noexcept {
		return reach < std::numeric_limits<double>::infinity() && reach * (1.0 + 1.0e-6) * double(lanes_of<Real>::unit) <= unit;
	}

	/// whether all sums c + a b of K products are exact in Real, from the ranges alone
	template<typename Real>
	constexpr bool exact(const extent& a, const extent& b, std::size_t K, const extent& c = {}) noexcept {
		return exact<Real>(a.largest * b.largest * double(K) + c.largest, std::min(a.unit * b.unit, c.unit));
	}

	/// n posits as floats or doubles
	template<unsigned nbits, unsigned es, typename bt, typename Real>
	POSIT_AVX2 inline void decode(const posit<nbits, es, bt>* x, std::size_t n, Real* y) noexcept {
		static_assert(vectorizable<nbits, es, bt>, "decode: this posit configuration has no vector code");
		static_assert(sizeof(*x) * 8u == nbits);
		using Eight = eight<nbits, es, lanes_of<Real>>;
		if (n >= 8) {
			for (std::size_t i = 0; i + 8 <= n; i += 8) Eight::load(x + i).to(y + i);
			if (n % 8 != 0) Eight::load(x + n - 8).to(y + n - 8);       // some once more
			return;
		}
		alignas(32) unsigned char part[nbits] = {};
		alignas(32) Real out[8];
		std::memcpy(part, x, n * sizeof(*x));
		Eight::load(part).to(out);
		for (std::size_t i = 0; i < n; ++i) y[i] = out[i];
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

	/// A matrix read in place: x(i, k) = data[row[i] + column[k]], of posits or decoded numbers. Offsets describe
	/// a matrix, its transpose, and the patches an image shows to a convolution alike
	template<typename T>
	struct operand {
		const T* data;
		const std::ptrdiff_t* row;
		const std::ptrdiff_t* column;
	};

	/// where a matrix of results goes: out(i, j) = data[row[i] + j * column]
	template<typename Posit>
	struct destination {
		Posit* data;
		const std::ptrdiff_t* row;
		std::ptrdiff_t column;
	};

	/// how many entries there were, and how many of them stages 0 and 1 left open, for tests and tuning
	struct statistics { std::uint64_t entries = 0, compensated = 0; };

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

	// a number of an operand as a double, and as a posit
	inline double native(float x) noexcept { return double(x); }
	inline double native(double x) noexcept { return x; }
	template<unsigned nbits, unsigned es, typename bt>
	inline double native(const posit<nbits, es, bt>& x) noexcept { return double(x); }

	/// c + the sum over k < K of a[a_column[k]] b[b_column[k]]
	template<bool exact_products, typename A, typename B>
	POSIT_AVX2 inline expansion compensated_dot(const A* a, const std::ptrdiff_t* a_column, const B* b, const std::ptrdiff_t* b_column, std::size_t K, double c) noexcept {
		compensated_sum<exact_products> sum;
		constexpr std::size_t step = compensated_sum<exact_products>::step;
		alignas(32) double x[step], y[step];
		for (std::size_t k = 0; k < K; k += step) {
			for (std::size_t i = 0; i < step; ++i) {
				const bool inside = k + i < K;
				x[i] = inside ? native(a[a_column[k + i]]) : 0.0;
				y[i] = inside ? native(b[b_column[k + i]]) : 0.0;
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
	template<unsigned nbits, unsigned es, typename bt, typename A, typename B>
	inline posit<nbits, es, bt> settle_dot(const A* a, const std::ptrdiff_t* a_column, const B* b, const std::ptrdiff_t* b_column, std::size_t K, const posit<nbits, es, bt>& c) {
		using Posit = posit<nbits, es, bt>;
		Posit result;
		if (settle(compensated_dot<(nbits <= 16u)>(a, a_column, b, b_column, K, double(c)), result)) return result;
		quire<Posit> q;
		q = c;
		for (std::size_t k = 0; k < K; ++k) q += quire_mul(Posit(a[a_column[k]]), Posit(b[b_column[k]]));
		return quire_resolve(q);
	}

	///////////////////////////////////////////////////////////////////
	///   sums to posits

	/// Eight arrays of eight encodings, from[i][j], as to[j * step + i], step counted in encodings
	template<unsigned nbits>
	POSIT_AVX2_INLINE void transpose_eight(const void* const* from, void* to, std::ptrdiff_t step) noexcept {
		unsigned char* const out = static_cast<unsigned char*>(to);
		step *= std::ptrdiff_t(nbits / 8u);
		if constexpr (nbits == 8u) {
			const auto pair = [&](std::size_t i) POSIT_AVX2 {
				return _mm_unpacklo_epi8(_mm_loadl_epi64(static_cast<const __m128i*>(from[i])), _mm_loadl_epi64(static_cast<const __m128i*>(from[i + 1])));
			};
			const __m128i a0 = pair(0), a1 = pair(2), a2 = pair(4), a3 = pair(6);
			const __m128i b0 = _mm_unpacklo_epi16(a0, a1), b1 = _mm_unpackhi_epi16(a0, a1), b2 = _mm_unpacklo_epi16(a2, a3), b3 = _mm_unpackhi_epi16(a2, a3);
			const __m128i c[4] = { _mm_unpacklo_epi32(b0, b2), _mm_unpackhi_epi32(b0, b2), _mm_unpacklo_epi32(b1, b3), _mm_unpackhi_epi32(b1, b3) };
			for (std::ptrdiff_t i = 0; i < 4; ++i) {
				_mm_storel_epi64(reinterpret_cast<__m128i*>(out + 2 * i * step), c[i]);
				_mm_storeh_pd(reinterpret_cast<double*>(out + (2 * i + 1) * step), _mm_castsi128_pd(c[i]));
			}
		}
		else if constexpr (nbits == 16u) {
			__m128i a[8], b[8];
			for (std::size_t i = 0; i < 4; ++i) {
				const __m128i x = _mm_loadu_si128(static_cast<const __m128i*>(from[2 * i])), y = _mm_loadu_si128(static_cast<const __m128i*>(from[2 * i + 1]));
				a[i] = _mm_unpacklo_epi16(x, y); a[i + 4] = _mm_unpackhi_epi16(x, y);
			}
			for (std::size_t i = 0; i < 8; i += 4) {
				b[i]     = _mm_unpacklo_epi32(a[i], a[i + 1]); b[i + 1] = _mm_unpackhi_epi32(a[i], a[i + 1]);
				b[i + 2] = _mm_unpacklo_epi32(a[i + 2], a[i + 3]); b[i + 3] = _mm_unpackhi_epi32(a[i + 2], a[i + 3]);
			}
			for (std::ptrdiff_t i = 0; i < 4; ++i) {
				const std::ptrdiff_t g = (i / 2) * 4 + i % 2;
				_mm_storeu_si128(reinterpret_cast<__m128i*>(out + 2 * i * step), _mm_unpacklo_epi64(b[g], b[g + 2]));
				_mm_storeu_si128(reinterpret_cast<__m128i*>(out + (2 * i + 1) * step), _mm_unpackhi_epi64(b[g], b[g + 2]));
			}
		}
		else {
			__m256i a[8], b[8];
			for (std::size_t i = 0; i < 8; i += 2) {
				const __m256i x = _mm256_loadu_si256(static_cast<const __m256i*>(from[i])), y = _mm256_loadu_si256(static_cast<const __m256i*>(from[i + 1]));
				a[i] = _mm256_unpacklo_epi32(x, y); a[i + 1] = _mm256_unpackhi_epi32(x, y);
			}
			for (std::size_t i = 0; i < 8; i += 4) {
				b[i]     = _mm256_unpacklo_epi64(a[i], a[i + 2]);     b[i + 1] = _mm256_unpackhi_epi64(a[i], a[i + 2]);
				b[i + 2] = _mm256_unpacklo_epi64(a[i + 1], a[i + 3]); b[i + 3] = _mm256_unpackhi_epi64(a[i + 1], a[i + 3]);
			}
			for (std::ptrdiff_t i = 0; i < 4; ++i) {
				_mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i * step), _mm256_permute2x128_si256(b[i], b[i + 4], 0x20));
				_mm256_storeu_si256(reinterpret_cast<__m256i*>(out + (i + 4) * step), _mm256_permute2x128_si256(b[i], b[i + 4], 0x31));
			}
		}
	}

	/// out(i, j) = encodings[i * stride + j] for i < rows, j < columns
	template<typename Posit>
	POSIT_AVX2 inline void write_block(const Posit* encodings, std::size_t stride, std::size_t rows, std::size_t columns, const destination<Posit>& out) noexcept {
		constexpr unsigned nbits = sizeof(Posit) * 8u;
		const std::ptrdiff_t* const row = out.row;
		if (out.column == 1) {
			for (std::size_t i = 0; i < rows; ++i) std::memcpy(static_cast<void*>(out.data + row[i]), encodings + i * stride, columns * sizeof(Posit));
			return;
		}
		// neighbouring rows, such as the pixels of an image, go out column by column
		std::size_t i = 0;
		for (; i + 8 <= rows; i += 8) {
			bool neighbors = true;
			for (std::size_t r = 1; r < 8; ++r) neighbors = neighbors && row[i + r] == row[i] + std::ptrdiff_t(r);
			if (!neighbors) break;
			std::size_t j = 0;
			for (; j + 8 <= columns; j += 8) {
				const void* from[8];
				for (std::size_t r = 0; r < 8; ++r) from[r] = encodings + (i + r) * stride + j;
				transpose_eight<nbits>(from, out.data + row[i] + std::ptrdiff_t(j) * out.column, out.column);
			}
			for (; j < columns; ++j) for (std::size_t r = 0; r < 8; ++r) out.data[row[i] + std::ptrdiff_t(j) * out.column + std::ptrdiff_t(r)] = encodings[(i + r) * stride + j];
		}
		for (; i < rows; ++i) for (std::size_t j = 0; j < columns; ++j) out.data[row[i] + std::ptrdiff_t(j) * out.column] = encodings[i * stride + j];
	}

	/// The encodings of n exact sums, eight at a time, n rounded up to a multiple of 8
	template<unsigned nbits, unsigned es, typename Real>
	POSIT_AVX2 inline void encode_row(const Real* s, std::size_t n, void* encodings) noexcept {
		for (std::size_t j = 0; j < n; j += 8) eight<nbits, es, lanes_of<Real>>::from(s + j).store(static_cast<unsigned char*>(encodings) + j * (nbits / 8u));
	}

	/// The encodings of n exact sums as posits: writes no more than n
	template<unsigned nbits, unsigned es, typename bt, typename Real>
	POSIT_AVX2 inline void encode_line(const Real* s, std::size_t n, posit<nbits, es, bt>* out) noexcept {
		using Eight = eight<nbits, es, lanes_of<Real>>;
		std::size_t j = 0;
		for (; j + 8 <= n; j += 8) Eight::from(s + j).store(out + j);
		if (j < n) {
			alignas(32) unsigned char part[nbits];
			Eight::from(s + j).store(part);
			std::memcpy(static_cast<void*>(out + j), part, (n - j) * sizeof(*out));
		}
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

	/// Turns blocks of sums into posits: stages 0 and 1 for all entries, and settle(i, j) for those left open
	template<unsigned nbits, unsigned es, typename bt, typename Real>
	class rounding {
	public:
		using Posit = posit<nbits, es, bt>;
		/// for blocks of up to rows by stride entries, stride a multiple of 8
		rounding(std::size_t rows, std::size_t stride) : stride_(stride), encodings_(rows * stride), open_(stride / 8u + 1u) {}

		/// s(i, j) = sums[i * stride + j]. bound[j]: the error bound of column j, or null when the sums are exact
		template<typename Settle>
		void run(const Real* sums, const Real* bound, std::size_t rows, std::size_t columns, const destination<Posit>& out, std::size_t first_row, statistics* count, Settle&& settle) {
			std::uint64_t settled = 0;
			for (std::size_t i = 0; i < rows; ++i) {
				Posit* const e = encodings_.data() + i * stride_;
				if (bound == nullptr) { encode_row<nbits, es>(sums + i * stride_, columns, e); continue; }
				round_row<nbits, es>(sums + i * stride_, bound, columns, e, open_.data());
				for (std::size_t j8 = 0; j8 * 8 < columns; ++j8) {
					for (unsigned bits = open_[j8]; bits != 0u; bits &= bits - 1u) {
						const std::size_t j = 8 * j8 + std::size_t(std::countr_zero(bits));
						if (j >= columns) break;
						e[j] = settle(i, j);
						++settled;
					}
				}
			}
			write_block(encodings_.data(), stride_, rows, columns, destination<Posit>{ out.data, out.row + first_row, out.column });
			if (count != nullptr) { count->entries += rows * columns; count->compensated += settled; }
		}

	private:
		std::size_t stride_;
		buffer<Posit> encodings_;
		buffer<std::uint8_t> open_;
	};

	///////////////////////////////////////////////////////////////////
	///   the kernel: rows times a panel of columns

	inline constexpr std::size_t block_terms = 256;                     // terms per call of a kernel: they stay in the first cache
	inline constexpr std::size_t kernel_rows = 6;                       // 6 x 2 sums, 2 columns and a row value fill the 16 registers
	template<typename Real>
	inline constexpr std::size_t panel_width = 2u * lanes_of<Real>::W;

	/// The unit roundoffs in the error bound of a sum of K products, relative to the sum of their magnitudes: every
	/// block of terms is summed on its own and added to the rest. The other ones cover the addend, and the
	/// rounding of the bound and of the sum with the bound
	inline double error_units(double K, double blocks) noexcept { return (std::min(K, double(block_terms)) + blocks + 4.0) * 1.0001; }
	inline double error_units(std::size_t K) noexcept { return error_units(double(K), double((K + block_terms - 1u) / block_terms)); }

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
		V s00 = L::zero(), s01 = s00, s10 = s00, s11 = s00, s20 = s00, s21 = s00, s30 = s00, s31 = s00, s40 = s00, s41 = s00, s50 = s00, s51 = s00;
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
		const auto add_to = [](Real* p, V x, V y) POSIT_AVX2 { L::store(p, L::add(L::load(p), x)); L::store(p + W, L::add(L::load(p + W), y)); };
		add_to(s, s00, s01);
		if constexpr (R > 1) add_to(s + stride, s10, s11);
		if constexpr (R > 2) add_to(s + 2 * stride, s20, s21);
		if constexpr (R > 3) add_to(s + 3 * stride, s30, s31);
		if constexpr (R > 4) add_to(s + 4 * stride, s40, s41);
		if constexpr (R > 5) add_to(s + 5 * stride, s50, s51);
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

	/// s(i, j) += the sum over k < K <= block_terms of a(row[i], column[k]) b(k, j) for all rows and one packed panel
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

	/// Columns j < here <= panel_width of an operand of posits side by side as native numbers, term by term, with zeros
	/// up to a whole panel. weight[j] += the sum of the magnitudes of column j, exact to K units of 2^-53
	template<typename L, unsigned nbits, unsigned es, typename bt>
	POSIT_AVX2 inline void pack(const posit<nbits, es, bt>* data, const std::ptrdiff_t* row, std::size_t here, const std::ptrdiff_t* column, std::size_t K,
	                            typename L::Real* to, double* weight) noexcept {
		using Posit = posit<nbits, es, bt>;
		using Eight = eight<nbits, es, L>;
		constexpr std::size_t width = panel_width<typename L::Real>;
		static const Posit zeros[8] = {};
		for (std::size_t part = 0; part < width; part += 8) {
			const std::size_t count = here <= part ? 0u : std::min<std::size_t>(here - part, 8u);
			const std::ptrdiff_t* const r = row + part;
			typename L::Real* const out = to + part;
			eight_doubles sum{ _mm256_setzero_pd(), _mm256_setzero_pd() };
			const auto store = [&](std::size_t k, const void* encodings) POSIT_AVX2 {
				const Eight x = Eight::load(encodings);
				x.to(out + k * width);
				const eight_doubles m = x.magnitudes();
				sum.lo = _mm256_add_pd(sum.lo, m.lo);
				sum.hi = _mm256_add_pd(sum.hi, m.hi);
			};
			bool neighbors = count == 8;
			for (std::size_t j = 1; j < count; ++j) neighbors = neighbors && r[j] == r[0] + std::ptrdiff_t(j);
			std::size_t k = 0;
			if (count == 0) {
				for (; k < K; ++k) for (std::size_t j = 0; j < 8; ++j) out[k * width + j] = 0;
			}
			else if (neighbors) {                                         // whole rows of the panel
				for (const Posit* from = data + r[0]; k < K; ++k) store(k, from + column[k]);
			}
			else while (k < K) {                                          // eight terms of eight columns, transposed, or a single one
				alignas(32) Posit block[64];
				const std::ptrdiff_t at = column[k];
				bool run = k + 8 <= K;
				for (std::size_t i = 1; run && i < 8; ++i) run = column[k + i] == at + std::ptrdiff_t(i);
				if (run) {
					const void* from[8];
					for (std::size_t j = 0; j < 8; ++j) from[j] = j < count ? data + r[j] + at : zeros;
					transpose_eight<nbits>(from, block, 8);
					for (std::size_t i = 0; i < 8; ++i) store(k + i, block + 8 * i);
					k += 8;
				}
				else {
					for (std::size_t j = 0; j < 8; ++j) block[j] = j < count ? data[r[j] + at] : zeros[0];
					store(k++, block);
				}
			}
			alignas(32) double total[8];
			_mm256_store_pd(total, sum.lo);
			_mm256_store_pd(total + 4, sum.hi);
			for (std::size_t j = 0; j < 8; ++j) weight[part + j] += total[j];
		}
	}

	///////////////////////////////////////////////////////////////////
	///   many dot products

	/// The operand b of  out(i, j) = c(j) + sum over k < K of a(i, k) b(j, k),  j < columns, every entry rounded
	/// once, packed for the kernel. Stages 2 and 3 read b and c again, so they have to outlive this object
	template<unsigned nbits, unsigned es, typename bt, typename Real>
	class products {
		using L = lanes_of<Real>;
	public:
		using Posit = posit<nbits, es, bt>;
		static_assert(vectorizable<nbits, es, bt>, "products: this posit configuration has no vector code");
		static constexpr std::size_t width = panel_width<Real>;

		/// range: that of b. c: one value per column, or none
		products(const operand<Posit>& b, const extent& range, std::size_t columns, std::size_t K, const Posit* c = nullptr)
			: b_(b), columns_(columns), K_(K), c_(c), range_(range), addend_(c != nullptr ? extent_of(c, columns) : extent{}),
			  panels_((columns + width - 1) / width), packed_(panels_ * width * K), weight_(panels_ * width) {
			for (std::size_t j = 0; j < panels_ * width; ++j) weight_[j] = 0.0;
			for (std::size_t p = 0; p < panels_; ++p) {
				pack<L>(b.data, b.row + p * width, std::min(columns - p * width, width), b.column, K, packed_.data() + p * width * K, &weight_[p * width]);
			}
		}

		/// the entries of rows first .. last - 1. range: that of a
		void run(const operand<Real>& a, const extent& range, std::size_t first, std::size_t last, const destination<Posit>& out, statistics* count = nullptr) const {
			constexpr std::size_t block_rows = 16 * kernel_rows;
			const std::size_t stride = panels_ * width, most_rows = std::min(last - first, block_rows);
			if (first >= last) return;
			buffer<Real> sums(most_rows * stride), start(stride), bound(stride);
			rounding<nbits, es, bt, Real> round(most_rows, stride);
			double heaviest = 0.0;
			for (std::size_t j = 0; j < stride; ++j) {
				start[j] = (c_ != nullptr && j < columns_) ? Real(c_[j]) : Real(0);
				bound[j] = Real(error_units(K_) * double(L::unit) * (range.largest * weight_[j] + std::fabs(double(start[j]))));
				raise(heaviest, weight_[j]);
			}
			const bool exact_sums = exact<Real>(range.largest * heaviest + addend_.largest, std::min(range.unit * range_.unit, addend_.unit));
			for (std::size_t i0 = first; i0 < last; i0 += block_rows) {
				const std::size_t rows = std::min(last - i0, block_rows);
				for (std::size_t i = 0; i < rows; ++i) std::memcpy(sums.data() + i * stride, start.data(), stride * sizeof(Real));
				for (std::size_t k0 = 0; k0 < K_; k0 += block_terms) {
					const std::size_t terms = std::min(K_ - k0, block_terms);
					for (std::size_t p = 0; p < panels_; ++p) {
						multiply_panel<L>(rows, terms, a.data, a.row + i0, a.column + k0, packed_.data() + (p * K_ + k0) * width, sums.data() + p * width, stride);
					}
				}
				round.run(sums.data(), exact_sums ? nullptr : bound.data(), rows, columns_, out, i0, count, [&](std::size_t i, std::size_t j) {
					return settle_dot(a.data + a.row[i0 + i], a.column, b_.data + b_.row[j], b_.column, K_, c_ != nullptr ? c_[j] : Posit(0));
				});
			}
		}

	private:
		operand<Posit> b_;
		std::size_t columns_, K_;
		const Posit* c_;
		extent range_, addend_;
		std::size_t panels_;
		buffer<Real> packed_;         // panels of width columns, k by k
		buffer<double> weight_;       // the sum of |b(j, k)| over k
	};

	/// The same product for one use of b: every panel of columns is packed block by block, multiplied by all rows
	/// and rounded before the next one, so that packed numbers and sums never leave the cache
	template<unsigned nbits, unsigned es, typename bt, typename Real>
	void multiply(const operand<Real>& a, const extent& range_a, std::size_t rows, const operand<posit<nbits, es, bt>>& b, const extent& range_b, std::size_t columns, std::size_t K,
	              const posit<nbits, es, bt>* c, const destination<posit<nbits, es, bt>>& out, statistics* count = nullptr) {
		using L = lanes_of<Real>;
		using Posit = posit<nbits, es, bt>;
		constexpr std::size_t width = panel_width<Real>, block_rows = 64 * kernel_rows;
		const std::size_t most_rows = std::min(rows, block_rows);
		if (rows == 0 || columns == 0) return;
		buffer<Real> packed(std::min(K, block_terms) * width), sums(most_rows * width);
		rounding<nbits, es, bt, Real> round(most_rows, width);
		const extent addend = c != nullptr ? extent_of(c, columns) : extent{};
		for (std::size_t j0 = 0; j0 < columns; j0 += width) {
			const std::size_t here = std::min(columns - j0, width);
			const destination<Posit> to{ out.data + std::ptrdiff_t(j0) * out.column, out.row, out.column };
			Real start[width] = {}, bound[width];
			for (std::size_t j = 0; j < here && c != nullptr; ++j) start[j] = Real(c[j0 + j]);
			for (std::size_t i0 = 0; i0 < rows; i0 += block_rows) {
				const std::size_t height = std::min(rows - i0, block_rows);
				for (std::size_t i = 0; i < height; ++i) std::memcpy(sums.data() + i * width, start, sizeof start);
				double weight[width] = {}, heaviest = 0.0;
				for (std::size_t k0 = 0; k0 < K; k0 += block_terms) {
					const std::size_t terms = std::min(K - k0, block_terms);
					pack<L>(b.data, b.row + j0, here, b.column + k0, terms, packed.data(), weight);
					multiply_panel<L>(height, terms, a.data, a.row + i0, a.column + k0, packed.data(), sums.data(), width);
				}
				for (std::size_t j = 0; j < width; ++j) {
					bound[j] = Real(error_units(K) * double(L::unit) * (range_a.largest * weight[j] + std::fabs(double(start[j]))));
					raise(heaviest, weight[j]);
				}
				const bool exact_sums = exact<Real>(range_a.largest * heaviest + addend.largest, std::min(range_a.unit * range_b.unit, addend.unit));
				round.run(sums.data(), exact_sums ? nullptr : bound, height, here, to, i0, count, [&](std::size_t i, std::size_t j) {
					return settle_dot(a.data + a.row[i0 + i], a.column, b.data + b.row[j0 + j], b.column, K, c != nullptr ? c[j0 + j] : Posit(0));
				});
			}
		}
	}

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
			: rows_(rows), columns_(columns), stride_((columns + width - 1) / width * width), sums_(rows * stride_), weight_(stride_), blocks_(stride_), packed_(block_terms * width) {
			for (std::size_t i = 0; i < rows * stride_; ++i) sums_[i] = 0.0;
			for (std::size_t j = 0; j < stride_; ++j) weight_[j] = blocks_[j] = 0.0;
		}

		/// s(i, j) += sum over k < K of a(i, k) b(j, k), with the ranges of a and b
		void add(const operand<double>& a, const extent& range_a, const operand<Posit>& b, const extent& range_b, std::size_t K) noexcept {
			for (std::size_t k0 = 0; k0 < K; k0 += block_terms) {
				const std::size_t terms = std::min(K - k0, block_terms);
				for (std::size_t j = 0; j < columns_; j += width) {
					double weight[width] = {};
					pack<L>(b.data, b.row + j, std::min(columns_ - j, width), b.column + k0, terms, packed_.data(), weight);
					for (std::size_t v = 0; v < width; ++v) { weight_[j + v] += range_a.largest * weight[v]; blocks_[j + v] += 1.0; }
					multiply_panel<L>(rows_, terms, a.data, a.row, a.column + k0, packed_.data(), sums_.data() + j, stride_);
				}
			}
			unit_ = std::min(unit_, range_a.unit * range_b.unit);
		}

		/// The same for column j alone and without zeros in b: b(k) are K numbers with the range range_b, and the rows
		/// are lines of run neighbours: a(l * run + v, k) = x[place[k] + line[l] + v]. Reads up to 3 numbers behind a line
		void add(std::size_t j, const double* x, const extent& range_a, const std::int32_t* place, const std::ptrdiff_t* line, std::size_t run,
		         const double* b, const extent& range_b, std::size_t K) noexcept {
			const std::size_t vectors = (run + L::W - 1) / L::W, lines = rows_ / run, most = patch_lines(vectors);
			const std::size_t groups = (lines + most - 1) / most;
			std::ptrdiff_t to[14];
			for (std::size_t l = 0; l < 14; ++l) to[l] = std::ptrdiff_t(l * vectors * L::W);
			double weight = 0.0;
			for (std::size_t k = 0; k < K; ++k) weight += std::fabs(b[k]);
			for (std::size_t g = 0; g < groups; ++g) {
				const std::size_t first = g * lines / groups, count = (g + 1) * lines / groups - first;
				alignas(32) double part[14 * L::W] = {};
				const patch_function<L> kernel = patch_kernel_for<L>(count, vectors);
				for (std::size_t k0 = 0; k0 < K; k0 += block_terms) kernel(std::min(K - k0, block_terms), b + k0, place + k0, x, line + first, part, to);
				for (std::size_t l = 0; l < count; ++l) for (std::size_t v = 0; v < run; ++v) sums_[((first + l) * run + v) * stride_ + j] += part[l * vectors * L::W + v];
			}
			weight_[j] += range_a.largest * weight;
			blocks_[j] += double((K + block_terms - 1) / block_terms) + 1.0;
			unit_ = std::min(unit_, range_a.unit * range_b.unit);
		}
		/// whether the lines of the function above are short enough for its kernel
		static constexpr bool short_lines(std::size_t run) noexcept { return run <= patch_vectors * L::W; }

		POSIT_AVX2 void merge(const product_sums& other) noexcept {
			for (std::size_t i = 0; i < rows_ * stride_; i += 4) _mm256_storeu_pd(&sums_[i], _mm256_add_pd(_mm256_loadu_pd(&sums_[i]), _mm256_loadu_pd(&other.sums_[i])));
			for (std::size_t j = 0; j < stride_; ++j) { weight_[j] += other.weight_[j]; blocks_[j] += other.blocks_[j] + 1.0; }
			unit_ = std::min(unit_, other.unit_);
		}

		/// settle(i, j) computes an entry that the error bound leaves open, from all its terms: see exact_sum in dot.hpp
		template<typename Settle>
		void round(const destination<Posit>& out, Settle&& settle, statistics* count = nullptr) const {
			buffer<double> bound(stride_);
			rounding<nbits, es, bt, double> round(rows_, stride_);
			double heaviest = 0.0;
			for (std::size_t j = 0; j < stride_; ++j) {
				bound[j] = error_units(double(block_terms), blocks_[j]) * L::unit * weight_[j];
				raise(heaviest, weight_[j]);
			}
			round.run(sums_.data(), exact<double>(heaviest, unit_) ? nullptr : bound.data(), rows_, columns_, out, 0, count, settle);
		}

	private:
		std::size_t rows_, columns_, stride_;
		buffer<double> sums_;
		buffer<double> weight_;       // a bound for the sum of |a(i, k) b(j, k)| over all k so far
		buffer<double> blocks_;       // how many partial sums were added to column j
		buffer<double> packed_;
		double unit_ = std::numeric_limits<double>::infinity();
	};

	///////////////////////////////////////////////////////////////////
	///   lines of neighbouring columns

	/// how many vectors of a line the kernel takes at once for a number of rows: at most 12 sums
	constexpr std::size_t line_vectors(std::size_t rows) noexcept { return rows == 1 ? 8 : rows == 2 ? 6 : rows == 3 ? 4 : rows == 4 ? 3 : 2; }

	/// s(r, j) += the sum over k < K of a[k * R + r] * x[column[k] + j], for R rows and C vectors of neighbours j
	template<typename L, std::size_t R, std::size_t C>
	POSIT_AVX2 inline void line_kernel(std::size_t K, const typename L::Real* a, const typename L::Real* x, const std::ptrdiff_t* column, typename L::Real* s, std::size_t stride) noexcept {
		using V = typename L::V;
		V sum[R][C];
		unroll<R>([&](auto r) POSIT_AVX2_STEP { unroll<C>([&](auto c) POSIT_AVX2_STEP { sum[r][c] = L::zero(); }); });
		for (std::size_t k = 0; k < K; ++k, a += R) {
			const typename L::Real* const from = x + column[k];
			if constexpr (C <= R) {
				V v[C];
				unroll<C>([&](auto c) POSIT_AVX2_STEP { v[c] = L::load(from + c * L::W); });
				unroll<R>([&](auto r) POSIT_AVX2_STEP {
					const V w = L::all(a + r);
					unroll<C>([&](auto c) POSIT_AVX2_STEP { sum[r][c] = L::fma(w, v[c], sum[r][c]); });
				});
			}
			else {
				V w[R];
				unroll<R>([&](auto r) POSIT_AVX2_STEP { w[r] = L::all(a + r); });
				unroll<C>([&](auto c) POSIT_AVX2_STEP {
					const V v = L::load(from + c * L::W);
					unroll<R>([&](auto r) POSIT_AVX2_STEP { sum[r][c] = L::fma(w[r], v, sum[r][c]); });
				});
			}
		}
		unroll<R>([&](auto r) POSIT_AVX2_STEP {
			unroll<C>([&](auto c) POSIT_AVX2_STEP { typename L::Real* const p = s + r * stride + c * L::W; L::store(p, L::add(L::load(p), sum[r][c])); });
		});
	}
	template<typename L>
	using line_function = void (*)(std::size_t, const typename L::Real*, const typename L::Real*, const std::ptrdiff_t*, typename L::Real*, std::size_t) noexcept;
	template<typename L>
	inline line_function<L> line_kernel_for(std::size_t rows, std::size_t vectors) noexcept {
		line_function<L> found = nullptr;
		unroll_scalar<6>([&](auto r) {
			constexpr std::size_t R = decltype(r)::value + 1;
			unroll_scalar<line_vectors(R)>([&](auto c) {
				constexpr std::size_t C = decltype(c)::value + 1;
				if (R == rows && C == vectors) found = &line_kernel<L, R, C>;
			});
		});
		return found;
	}

	/// The operand a of  out(i, j) = c(i) + sum over k < K of a(i, k) x[column[k] + j]  for the neighbours j < n of a
	/// line, such as the pixels of a row of an image that a convolution computes. x is read in place, up to 7
	/// numbers behind the line. Stages 2 and 3 read a and c again, so they have to outlive this object
	template<unsigned nbits, unsigned es, typename bt, typename Real>
	class line_products {
		using L = lanes_of<Real>;
		static constexpr std::size_t W = L::W;
	public:
		using Posit = posit<nbits, es, bt>;
		static_assert(vectorizable<nbits, es, bt>, "line_products: this posit configuration has no vector code");

		/// How the kernel tiles a line: groups of up to so many rows, by as many vectors as registers allow. steps: half
		/// cycles per term, as there are two multipliers, which need 8 sums at a time. calls: of the kernel
		struct tiling { std::size_t rows, steps, calls; };
		static tiling plan(std::size_t rows, std::size_t n) noexcept {
			tiling best{ 1, std::numeric_limits<std::size_t>::max(), 0 };
			for (std::size_t R : { 6u, 4u, 3u, 2u, 1u }) {
				tiling t{ R, 0, 0 };
				split(rows, R, [&](std::size_t, std::size_t r) {
					split((n + W - 1) / W, line_vectors(R), [&](std::size_t, std::size_t v) { t.steps += std::max<std::size_t>(r * v, 8); ++t.calls; });
				});
				if (t.steps < best.steps) best = t;
			}
			return best;
		}

		/// range: that of a. c: one value per row, or none
		line_products(const operand<Posit>& a, const extent& range, std::size_t rows, std::size_t K, std::size_t n, const Posit* c = nullptr)
			: a_(a), rows_(rows), K_(K), n_(n), stride_((n + 7) / 8 * 8), c_(c), range_(range), addend_(c != nullptr ? extent_of(c, rows) : extent{}), packed_(rows * K), weight_(rows, 0.0) {
			const std::size_t vectors = (n + W - 1) / W, best = plan(rows, n).rows;
			split(vectors, line_vectors(best), [&](std::size_t first, std::size_t count) { tiles_.push_back({ first * W, count }); });
			split(rows, best, [&](std::size_t first, std::size_t count) {
				group g{ first, count, {} };
				for (const tile& t : tiles_) g.kernel.push_back(line_kernel_for<L>(count, t.vectors));
				groups_.push_back(g);
				Real* to = packed_.data() + first * K;
				std::vector<Real> line(K);
				std::vector<Posit> encoded(K);
				for (std::size_t r = 0; r < count; ++r) {
					for (std::size_t k = 0; k < K; ++k) encoded[k] = a.data[a.row[first + r] + a.column[k]];
					decode(encoded.data(), K, line.data());
					double sum = 0.0;
					for (std::size_t k = 0; k < K; ++k) { to[k * count + r] = line[k]; sum += std::fabs(double(line[k])); }
					weight_[first + r] = sum;
				}
			});
		}

		/// a line of x, that starts at data[from], with the terms first <= k < last, the others being zero, and
		/// its results out(i, j) = out[to + i * out_row + j]
		struct line { std::ptrdiff_t from; std::size_t first, last; std::ptrdiff_t to; };

		/// range: that of x
		void run(const Real* data, const std::ptrdiff_t* column, const extent& range, const line* lines, std::size_t count, Posit* out, std::ptrdiff_t out_row, statistics* counts = nullptr) const {
			buffer<Real> sums(6 * stride_), bound(stride_);
			rounding<nbits, es, bt, Real> round(6, stride_);
			double heaviest = 0.0;
			for (double w : weight_) raise(heaviest, w);
			const bool exact_sums = exact<Real>(range.largest * heaviest + addend_.largest, std::min(range.unit * range_.unit, addend_.unit));
			const double units = error_units(K_) * double(L::unit);
			for (std::size_t l = 0; l < count; ++l) {
				const Real* const x = data + lines[l].from;
				const std::size_t first = lines[l].first, last = lines[l].last;
				for (const group& g : groups_) {
					for (std::size_t r = 0; r < g.rows; ++r) {
						const Real start = c_ != nullptr ? Real(c_[g.first + r]) : Real(0);
						for (std::size_t j = 0; j < stride_; ++j) sums[r * stride_ + j] = start;
					}
					const Real* const a = packed_.data() + g.first * K_;
					for (std::size_t k0 = first; k0 < last; k0 += block_terms) {
						const std::size_t terms = std::min(last - k0, block_terms);
						for (std::size_t t = 0; t < tiles_.size(); ++t) g.kernel[t](terms, a + k0 * g.rows, x + tiles_[t].first, column + k0, sums.data() + tiles_[t].first, stride_);
					}
					for (std::size_t r = 0; r < g.rows; ++r) {
						const std::size_t i = g.first + r;
						const std::ptrdiff_t to = lines[l].to + std::ptrdiff_t(i) * out_row;
						if (exact_sums) {
							encode_line(sums.data() + r * stride_, n_, out + to);
							if (counts != nullptr) counts->entries += n_;
							continue;
						}
						const Real e = Real(units * (range.largest * weight_[i] + (c_ != nullptr ? std::fabs(double(c_[i])) : 0.0)));
						for (std::size_t j = 0; j < stride_; ++j) bound[j] = e;
						round.run(sums.data() + r * stride_, bound.data(), 1, n_, { out, &to, 1 }, 0, counts, [&](std::size_t, std::size_t j) {
							return settle_dot(a_.data + a_.row[i], a_.column + first, x + j, column + first, last - first, c_ != nullptr ? c_[i] : Posit(0));
						});
					}
				}
			}
		}

	private:
		struct tile { std::size_t first, vectors; };
		struct group { std::size_t first, rows; std::vector<line_function<L>> kernel; };
		// n in parts of at most most, as even as possible
		template<typename F>
		static constexpr void split(std::size_t n, std::size_t most, F&& f) {
			const std::size_t parts = (n + most - 1) / most;
			for (std::size_t p = 0; p < parts; ++p) f(p * n / parts, (p + 1) * n / parts - p * n / parts);
		}
		operand<Posit> a_;
		std::size_t rows_, K_, n_, stride_;
		const Posit* c_;
		extent range_, addend_;
		buffer<Real> packed_;         // groups of rows, k by k
		std::vector<double> weight_;  // the sum of |a(i, k)| over k
		std::vector<tile> tiles_;
		std::vector<group> groups_;
	};

#endif // POSIT_BATCH_AVX2

}}} // namespace sw::universal::posit_batch
