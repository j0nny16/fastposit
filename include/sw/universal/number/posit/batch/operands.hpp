#pragma once
// operands.hpp: what all sums of products of posit arrays share: ranges, memory, the careful sums, and the rounding
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// The kernels are in products.hpp, for floats and doubles, and integer_products.hpp, for 16-bit integers. They leave an entry open
// when their error bound does not tell which of two posits the exact sum rounds to. Then the compensated sum below
// decides, or the quire: these are the stages 2 and 3 of products.hpp.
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
#include <universal/number/posit/posit_native.hpp>
#include <universal/number/posit/batch/vector_codec.hpp>

namespace sw { namespace universal { namespace posit_batch {

#if POSIT_BATCH_AVX2

	// f(0) ... f(N - 1), with the index as a constant
	template<std::size_t N, typename F>
	constexpr void unroll_scalar(F&& f) noexcept {
		[&]<std::size_t... i>(std::index_sequence<i...>) { (f(std::integral_constant<std::size_t, i>{}), ...); }(std::make_index_sequence<N>{});
	}
	template<std::size_t N, typename F>
	POSIT_AVX2_INLINE void unroll(F&& f) noexcept {
		[&]<std::size_t... i>(std::index_sequence<i...>) __attribute__((target("avx2,fma"), always_inline)) { (f(std::integral_constant<std::size_t, i>{}), ...); }(std::make_index_sequence<N>{});
	}
	// for lambdas that are part of vector code
#define POSIT_AVX2_STEP __attribute__((target("avx2,fma"), always_inline))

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
		return power_of_two(int(posit_word::double_bits<nbits, es>(code) >> 52) - 1023 - (rest > int(es) ? rest - int(es) : 0));
	}

	/// The first n < 32 bytes at from, with zeros behind them. A copy through memory would hold up the load that follows it
	POSIT_AVX2_INLINE __m256i first_bytes(const void* from, std::size_t n) noexcept {
		const unsigned char* const p = static_cast<const unsigned char*>(from);
		const std::size_t words = n / 4u, more = n % 4u;
		const __m256i index = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), end = _mm256_set1_epi32(int(words));
		__m256i x = _mm256_maskload_epi32(reinterpret_cast<const int*>(p), _mm256_cmpgt_epi32(end, index));
		if (more != 0u) {
			const unsigned char* const q = p + 4u * words;
			const unsigned tail = unsigned(q[0]) | unsigned(q[more / 2u]) << (8u * (more / 2u)) | unsigned(q[more - 1u]) << (8u * (more - 1u));
			x = _mm256_or_si256(x, _mm256_and_si256(_mm256_set1_epi32(int(tail)), _mm256_cmpeq_epi32(end, index)));
		}
		return x;
	}

	/// The range of posits that come in several arrays, from the smallest and the largest encoding of their magnitudes
	template<unsigned nbits, unsigned es, typename bt>
	class extent_finder {
		static_assert(vectorizable<nbits, es, bt>, "extent_finder: this posit configuration has no vector code");
		using Code = std::conditional_t<nbits == 8u, std::uint8_t, std::conditional_t<nbits == 16u, std::uint16_t, std::uint32_t>>;
		static_assert(sizeof(posit<nbits, es, bt>) == sizeof(Code));
		static constexpr std::size_t step = 32u / sizeof(Code);
	public:
		extent_finder() noexcept : top_{} { std::memset(low_, 0xFF, sizeof low_); }

		POSIT_AVX2 void add(const posit<nbits, es, bt>* x, std::size_t n) noexcept {
			__m256i top = _mm256_load_si256(reinterpret_cast<const __m256i*>(top_)), low = _mm256_load_si256(reinterpret_cast<const __m256i*>(low_));
			const auto take_vector = [&](__m256i u) POSIT_AVX2_STEP {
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
			};
			const auto take = [&](const posit<nbits, es, bt>* from) POSIT_AVX2_STEP { take_vector(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(from))); };
			std::size_t i = 0;
			for (; i + step <= n; i += step) take(x + i);
			if (i < n) {
				if (n >= step) take(x + n - step);                     // some once more
				else take_vector(first_bytes(x, n * sizeof(Code)));
			}
			_mm256_store_si256(reinterpret_cast<__m256i*>(top_), top);
			_mm256_store_si256(reinterpret_cast<__m256i*>(low_), low);
		}

		POSIT_AVX2 extent range() const noexcept {
			// the complement of the largest is the smallest one, too
			const std::uint32_t largest = std::uint32_t(Code(~smallest_of(_mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(top_)), _mm256_set1_epi32(-1)))));
			const std::uint32_t smallest = smallest_of(_mm256_load_si256(reinterpret_cast<const __m256i*>(low_))) + 1u;
			extent range;
			if (largest == 0u) return range;
			range.largest = largest > posit_word::maxpos<nbits> ? std::numeric_limits<double>::infinity() : std::bit_cast<double>(posit_word::double_bits<nbits, es>(largest));
			range.unit = unit_at<nbits, es>(std::min(smallest, std::uint32_t(posit_word::maxpos<nbits>)));
			return range;
		}

	private:
		POSIT_AVX2_INLINE static std::uint32_t smallest_of(__m256i x) noexcept {
			const auto smaller = [](__m128i a, __m128i b) POSIT_AVX2_STEP {
				if constexpr (nbits == 8u) return _mm_min_epu8(a, b);
				else if constexpr (nbits == 16u) return _mm_min_epu16(a, b);
				else return _mm_min_epu32(a, b);
			};
			__m128i m = smaller(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1));
			m = smaller(m, _mm_srli_si128(m, 8));
			m = smaller(m, _mm_srli_si128(m, 4));
			if constexpr (nbits <= 16u) m = smaller(m, _mm_srli_si128(m, 2));
			if constexpr (nbits == 8u) m = smaller(m, _mm_srli_si128(m, 1));
			return std::uint32_t(Code(_mm_cvtsi128_si32(m)));
		}
		alignas(32) unsigned char top_[32], low_[32];
	};

	/// the range of n posits
	template<unsigned nbits, unsigned es, typename bt>
	inline extent extent_of(const posit<nbits, es, bt>* x, std::size_t n) noexcept {
		extent_finder<nbits, es, bt> found;
		found.add(x, n);
		return found.range();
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
		if (n == 0) return;                                              // x may be null, which memcpy does not take
		alignas(32) unsigned char part[nbits] = {};
		alignas(32) Real out[8];
		std::memcpy(part, x, n * sizeof(*x));
		Eight::load(part).to(out);
		for (std::size_t i = 0; i < n; ++i) y[i] = out[i];
	}

	/// Uninitialized memory for n elements on a cache line boundary: a vector load across two lines costs two. Up to
	/// `near` elements are inside the object, for small matrices that take less time than a request for memory
	template<typename T, std::size_t near = 0>
	class buffer {
	public:
		explicit buffer(std::size_t n) : p_(n <= near ? reinterpret_cast<T*>(inside_) : static_cast<T*>(::operator new(n * sizeof(T) + 1u, std::align_val_t(64)))) {}
		~buffer() { if (p_ != reinterpret_cast<T*>(inside_)) ::operator delete(p_, std::align_val_t(64)); }
		buffer(const buffer&) = delete;
		buffer& operator=(const buffer&) = delete;
		T* data() noexcept { return p_; }
		const T* data() const noexcept { return p_; }
		T& operator[](std::size_t i) noexcept { return p_[i]; }
		const T& operator[](std::size_t i) const noexcept { return p_[i]; }
	private:
		static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>);
		T* p_;
		alignas(near != 0u ? 64u : alignof(T*)) unsigned char inside_[near != 0u ? near * sizeof(T) : 1u];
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
				_mm_storeh_pi(reinterpret_cast<__m64*>(out + (2 * i + 1) * step), _mm_castsi128_ps(c[i]));      // needs no alignment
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

	// whether the places column[k] are neighbors
	inline bool are_neighbors(const std::ptrdiff_t* column, std::size_t K) noexcept {
		for (std::size_t k = 1; k < K; ++k) if (column[k] != column[0] + std::ptrdiff_t(k)) return false;
		return true;
	}

	/// The terms k < K of the first of `rows` rows of an operand as lines, `stride` numbers apart: of eight rows if they lie
	/// side by side in memory, such as the patches of an image around neighboring pixels, else of one. Returns how many. Doubles
	/// become floats: for values of 8 bits
	template<typename T, typename Line>
	POSIT_AVX2 inline std::size_t collect_lines(const T* data, const std::ptrdiff_t* row, std::size_t rows, const std::ptrdiff_t* column, std::size_t K, Line* lines, std::size_t stride) noexcept {
		const T* const from = data + row[0];
		if (rows < 8u || !are_neighbors(row, 8u)) {
			for (std::size_t k = 0; k < K; ++k) lines[k] = Line(from[column[k]]);
			return 1;
		}
		std::size_t k = 0;
		for (; k + 8u <= K; k += 8u) {
			const void* eight_rows[8];
			if constexpr (std::is_same_v<T, double>) {
				static_assert(std::is_same_v<Line, float>);
				alignas(32) float narrow[64];
				for (std::size_t i = 0; i < 8u; ++i) {
					const double* const x = from + column[k + i];
					_mm_store_ps(narrow + 8 * i, _mm256_cvtpd_ps(_mm256_loadu_pd(x)));
					_mm_store_ps(narrow + 8 * i + 4, _mm256_cvtpd_ps(_mm256_loadu_pd(x + 4)));
					eight_rows[i] = narrow + 8 * i;
				}
				transpose_eight<32>(eight_rows, lines + k, std::ptrdiff_t(stride));
			}
			else {
				static_assert(std::is_same_v<Line, T>);
				for (std::size_t i = 0; i < 8u; ++i) eight_rows[i] = from + column[k + i];
				transpose_eight<8 * sizeof(T)>(eight_rows, lines + k, std::ptrdiff_t(stride));
			}
		}
		for (; k < K; ++k) for (std::size_t r = 0; r < 8u; ++r) lines[r * stride + k] = Line(from[column[k] + std::ptrdiff_t(r)]);
		return 8;
	}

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

	/// The terms of one line of an operand, read as doubles, up to 64 at a time: x[column[k]]
	template<typename T>
	class terms_of {
	public:
		terms_of(const T* x, const std::ptrdiff_t* column, std::size_t K) noexcept : x_(x), column_(column), neighbors_(are_neighbors(column, K)) {}
		POSIT_AVX2 void read(std::size_t k, std::size_t n, double* to) const noexcept {
			if constexpr (std::is_floating_point_v<T>) { for (std::size_t i = 0; i < n; ++i) to[i] = double(x_[column_[k + i]]); }
			else if (neighbors_) decode(x_ + column_[k], n, to);
			else {
				T codes[64];
				for (std::size_t i = 0; i < n; ++i) std::memcpy(static_cast<void*>(codes + i), x_ + column_[k + i], sizeof(T));
				decode(codes, n, to);
			}
		}
	private:
		const T* x_;
		const std::ptrdiff_t* column_;
		bool neighbors_;
	};
	/// The same for native numbers with a constant step
	template<typename Real>
	class terms_apart {
	public:
		terms_apart(const Real* x, std::size_t step) noexcept : x_(x), step_(step) {}
		void read(std::size_t k, std::size_t n, double* to) const noexcept { for (std::size_t i = 0; i < n; ++i) to[i] = double(x_[(k + i) * step_]); }
	private:
		const Real* x_;
		std::size_t step_;
	};

	/// c + the sum over k < K of a(k) b(k)
	template<bool exact_products, typename A, typename B>
	POSIT_AVX2 inline expansion compensated_dot(const A& a, const B& b, std::size_t K, double c) noexcept {
		compensated_sum<exact_products> sum;
		constexpr std::size_t step = compensated_sum<exact_products>::step;
		static_assert(64u % step == 0u);
		alignas(32) double x[64], y[64];
		for (std::size_t k = 0; k < K; k += 64u) {
			const std::size_t n = std::min<std::size_t>(K - k, 64u);
			a.read(k, n, x);
			b.read(k, n, y);
			for (std::size_t i = n; i % step != 0u; ++i) x[i] = y[i] = 0.0;
			for (std::size_t i = 0; i < n; i += step) sum.add(x + i, y + i);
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
	inline posit<nbits, es, bt> settle_terms(const A& a, const B& b, std::size_t K, const posit<nbits, es, bt>& c) {
		using Posit = posit<nbits, es, bt>;
		Posit result;
		const expansion sum = compensated_dot<(nbits <= 16u)>(a, b, K, double(c));
		if (settle(sum, result)) return result;
		double x[64], y[64];
		if (sum.hi != sum.hi) {
			// a NaR makes the sum NaR, unless its factor is 0
			if (c.isnar()) return c;
			for (std::size_t k = 0; k < K; k += 64u) {
				const std::size_t n = std::min<std::size_t>(K - k, 64u);
				a.read(k, n, x);
				b.read(k, n, y);
				for (std::size_t i = 0; i < n; ++i) if ((x[i] != x[i] && y[i] != 0.0) || (y[i] != y[i] && x[i] != 0.0)) return Posit(SpecificValue::nar);
			}
		}
		quire<Posit> q;
		q = c;
		for (std::size_t k = 0; k < K; k += 64u) {
			const std::size_t n = std::min<std::size_t>(K - k, 64u);
			a.read(k, n, x);
			b.read(k, n, y);
			for (std::size_t i = 0; i < n; ++i) q += quire_mul(Posit(x[i]), Posit(y[i]));
		}
		return quire_resolve(q);
	}
	template<unsigned nbits, unsigned es, typename bt, typename A, typename B>
	inline posit<nbits, es, bt> settle_dot(const A* a, const std::ptrdiff_t* a_column, const B* b, const std::ptrdiff_t* b_column, std::size_t K, const posit<nbits, es, bt>& c) {
		return settle_terms(terms_of<A>(a, a_column, K), terms_of<B>(b, b_column, K), K, c);
	}

	///////////////////////////////////////////////////////////////////
	///   sums to posits

	/// out(i, j) = encodings[i * stride + j] for i < rows, j < columns
	template<typename Posit>
	POSIT_AVX2 inline void write_block(const Posit* encodings, std::size_t stride, std::size_t rows, std::size_t columns, const destination<Posit>& out) noexcept {
		constexpr unsigned nbits = sizeof(Posit) * 8u;
		const std::ptrdiff_t* const row = out.row;
		if (out.column == 1) {
			const std::size_t bytes = columns * sizeof(Posit);
			if (bytes == 16u) for (std::size_t i = 0; i < rows; ++i) _mm_storeu_si128(reinterpret_cast<__m128i*>(out.data + row[i]), _mm_loadu_si128(reinterpret_cast<const __m128i*>(encodings + i * stride)));
			else if (bytes == 32u) for (std::size_t i = 0; i < rows; ++i) _mm256_storeu_si256(reinterpret_cast<__m256i*>(out.data + row[i]), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(encodings + i * stride)));
			else for (std::size_t i = 0; i < rows; ++i) std::memcpy(static_cast<void*>(out.data + row[i]), encodings + i * stride, bytes);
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

	// Rounding by one addition, as in posit_native.hpp: the number to add to a double, by its sign and exponent. The sum has the
	// encoding in its lowest bits. NaN for infinities and NaN
	template<unsigned nbits, unsigned es>
	POSIT_AVX2_INLINE __m256d grid_of(__m256d s) noexcept {
		// a gather waits for the old value of its register: this one is new, which gcc must not see through
		__m256i all = _mm256_set1_epi64x(-1);
		__asm__("" : "+x"(all));
		const double* const addend = posit_native::rounding<nbits, es>.addend;      // no comma in what may be a macro's argument
		return _mm256_mask_i64gather_pd(_mm256_setzero_pd(), addend, _mm256_srli_epi64(_mm256_castpd_si256(s), 52), _mm256_castsi256_pd(all), 8);
	}
	// the encodings in eight such sums to memory
	template<unsigned nbits>
	POSIT_AVX2_INLINE void store_low_bits(void* p, __m256d t0, __m256d t1) noexcept {
		const __m256i t = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castpd_ps(t0), _mm256_castpd_ps(t1), 0x88));      // 0 1 4 5  2 3 6 7
		if constexpr (nbits == 32u) _mm256_storeu_si256(static_cast<__m256i*>(p), _mm256_permute4x64_epi64(t, 0xD8));
		else {
			const __m256i low = nbits == 16u ? _mm256_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1)
			                                 : _mm256_setr_epi8(0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
			const __m256i u = _mm256_shuffle_epi8(t, low);
			if constexpr (nbits == 16u) _mm_storeu_si128(static_cast<__m128i*>(p), _mm_unpacklo_epi32(_mm256_castsi256_si128(u), _mm256_extracti128_si256(u, 1)));
			else _mm_storel_epi64(static_cast<__m128i*>(p), _mm_unpacklo_epi16(_mm256_castsi256_si128(u), _mm256_extracti128_si256(u, 1)));
		}
	}

	/// The encodings of n exact sums, eight at a time, n rounded up to a multiple of 8
	template<unsigned nbits, unsigned es, typename Real>
	POSIT_AVX2 inline void encode_row(const Real* s, std::size_t n, void* encodings) noexcept {
		unsigned char* const to = static_cast<unsigned char*>(encodings);
		if constexpr (std::is_same_v<Real, double>) {
			for (std::size_t j = 0; j < n; j += 8) {
				const __m256d s0 = _mm256_loadu_pd(s + j), s1 = _mm256_loadu_pd(s + j + 4);
				store_low_bits<nbits>(to + j * (nbits / 8u), _mm256_add_pd(s0, grid_of<nbits, es>(s0)), _mm256_add_pd(s1, grid_of<nbits, es>(s1)));
			}
		}
		else for (std::size_t j = 0; j < n; j += 8) eight<nbits, es, lanes_of<Real>>::from(s + j).store(to + j * (nbits / 8u));
	}

	/// The encodings of n exact sums as posits: writes no more than n
	template<unsigned nbits, unsigned es, typename bt, typename Real>
	POSIT_AVX2 inline void encode_line(const Real* s, std::size_t n, posit<nbits, es, bt>* out) noexcept {
		const std::size_t whole = n / 8u * 8u;
		encode_row<nbits, es>(s, whole, out);
		if (whole < n) {
			alignas(32) unsigned char part[nbits];
			encode_row<nbits, es>(s + whole, 8u, part);
			std::memcpy(static_cast<void*>(out + whole), part, (n - whole) * sizeof(*out));
		}
	}

	/// Stage 1 for one row: the encodings of n sums s, each off by at most e[j] row, eight at a time, n rounded up to a multiple of
	/// 8. Bit j of open is set for an entry the bound does not settle
	template<unsigned nbits, unsigned es, typename Real>
	POSIT_AVX2 inline void round_row(const Real* s, const Real* e, Real row, std::size_t n, void* encodings, std::uint8_t* open) noexcept {
		constexpr std::size_t bytes = nbits / 8u;
		unsigned char* const to = static_cast<unsigned char*>(encodings);
		if constexpr (std::is_same_v<Real, float>) {
			// both ends of the interval are rounded, perhaps to a number halfway between two posits: a wider interval makes up for it
			const __m256 factor = _mm256_set1_ps(row), sign = _mm256_set1_ps(-0.0f), wider = _mm256_set1_ps(0x1p-22f);
			for (std::size_t j = 0; j < n; j += 8) {
				const __m256 v = _mm256_loadu_ps(s + j), r = _mm256_fmadd_ps(_mm256_loadu_ps(e + j), factor, _mm256_mul_ps(_mm256_andnot_ps(sign, v), wider)), top = _mm256_add_ps(v, r);
				const __m256i below = encode_ps<nbits, es>(_mm256_sub_ps(v, r)), above = encode_ps<nbits, es>(top);
				const unsigned finite = unsigned(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_sub_ps(top, top), _mm256_setzero_ps(), _CMP_EQ_OQ)));
				const unsigned same = unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(below, above))));
				open[j / 8] = std::uint8_t(~(same & finite));
				store_encodings<nbits>(to + j * bytes, below);
			}
		}
		else {
			const __m256d factor = _mm256_set1_pd(row), sign = _mm256_set1_pd(-0.0), binade = _mm256_castsi256_pd(_mm256_set1_epi64x(std::int64_t(std::uint64_t(0xFFF) << 52)));
			// The sum, less the grid's number, is s rounded, and s less that is exact. Where posits are evenly spaced, s lies half a
			// step less this distance away from the next number that is halfway between two posits. Below a power of two the
			// steps may be shorter, by a factor of up to 8. So a bound that is less than an eighth of half a step settles
			// these cases, too: the exact sum is then no further below the power of two than half of the shorter step
			const auto four = [&](const Real* sum, const Real* bound, unsigned& settled) POSIT_AVX2_STEP {
				const __m256d v = _mm256_loadu_pd(sum), r = _mm256_mul_pd(_mm256_loadu_pd(bound), factor);
				const __m256d grid = grid_of<nbits, es>(v), t = _mm256_add_pd(v, grid);
				const __m256d off = _mm256_andnot_pd(sign, _mm256_sub_pd(v, _mm256_sub_pd(t, grid)));
				const __m256d half = _mm256_mul_pd(_mm256_and_pd(grid, binade), _mm256_set1_pd(0x1p-53)), eighth = _mm256_mul_pd(half, _mm256_set1_pd(0.125));
				settled = unsigned(_mm256_movemask_pd(_mm256_and_pd(_mm256_cmp_pd(_mm256_add_pd(off, r), half, _CMP_LT_OQ), _mm256_cmp_pd(r, eighth, _CMP_LT_OQ))));
				return t;
			};
			for (std::size_t j = 0; j < n; j += 8) {
				unsigned low = 0u, high = 0u;
				const __m256d t0 = four(s + j, e + j, low), t1 = four(s + j + 4, e + j + 4, high);
				open[j / 8] = std::uint8_t(~(low | high << 4));
				store_low_bits<nbits>(to + j * bytes, t0, t1);
			}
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
			run(sums, stride_, bound, nullptr, rows, columns, { out.data, out.row + first_row, out.column }, count, settle);
		}
		/// s(i, j) = sums[i * next + j], off by at most bound[j] row_bound[i]
		template<typename Settle>
		void run(const Real* sums, std::size_t next, const Real* bound, const Real* row_bound, std::size_t rows, std::size_t columns, const destination<Posit>& out, statistics* count, Settle&& settle) {
			std::uint64_t settled = 0;
			for (std::size_t i = 0; i < rows; ++i) {
				Posit* const e = encodings_.data() + i * stride_;
				if (bound == nullptr) { encode_row<nbits, es>(sums + i * next, columns, e); continue; }
				round_row<nbits, es>(sums + i * next, bound, row_bound != nullptr ? row_bound[i] : Real(1), columns, e, open_.data());
				for (std::size_t j8 = 0; j8 * 8 < columns; ++j8) {
					for (unsigned bits = open_[j8]; bits != 0u; bits &= bits - 1u) {
						const std::size_t j = 8 * j8 + std::size_t(std::countr_zero(bits));
						if (j >= columns) break;
						e[j] = settle(i, j);
						++settled;
					}
				}
			}
			write_block(encodings_.data(), stride_, rows, columns, out);
			if (count != nullptr) { count->entries += rows * columns; count->compensated += settled; }
		}

	private:
		std::size_t stride_;
		buffer<Posit, 1024> encodings_;
		buffer<std::uint8_t> open_;
	};

	///////////////////////////////////////////////////////////////////
	///   the shape of the kernels

	inline constexpr std::size_t block_terms = 256;                     // terms per call of a kernel: they stay in the first cache
	inline constexpr std::size_t kernel_rows = 6;                       // 6 x 2 sums, 2 columns and a row value fill the 16 registers

	/// how many rows the kernel takes next. A few rows cost as much as four, so the last ones go in two halves
	constexpr std::size_t next_rows(std::size_t left) noexcept {
		return left >= 2 * kernel_rows ? kernel_rows : left > kernel_rows ? (left + 1) / 2 : left;
	}

#endif // POSIT_BATCH_AVX2

}}} // namespace sw::universal::posit_batch
