#pragma once
// vector_codec.hpp: many posits at once to and from float and double, with AVX2
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// The algorithms are those of posit_word.hpp, on 8 lanes of 32 bits or 4 of 64. AVX2 has no count of
// leading zeros, so the length of the regime is read from the exponent of the integer converted to a
// float. The functions carry a target attribute, so a program built without -mavx2 can hold them;
// callers ask available() first. Results are bit for bit those of the scalar conversions.
#include <bit>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <universal/number/posit/posit_word.hpp>

// POSIT_BATCH_AVX2: 1 compiles the vector code. It needs the gcc and clang target attribute, and arithmetic
// that keeps rounding errors and NaN: not -ffast-math
#if !defined(POSIT_BATCH_AVX2)
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__FAST_MATH__)
#define POSIT_BATCH_AVX2 1
#else
#define POSIT_BATCH_AVX2 0
#endif
#endif

#if POSIT_BATCH_AVX2
#include <immintrin.h>
#define POSIT_AVX2        __attribute__((target("avx2,fma")))
#define POSIT_AVX2_INLINE __attribute__((target("avx2,fma"), always_inline)) inline
#endif

namespace sw { namespace universal { namespace posit_batch {

	/// whether the arithmetic of a configuration can run in native floating point: the storage is an array
	/// of 8, 16 or 32-bit integers, and the product of any two values is far from a double's limits
	template<unsigned nbits, unsigned es, typename bt>
	inline constexpr bool vectorizable = POSIT_BATCH_AVX2 != 0 && posit_word::supported<nbits, es> &&
		(nbits == 8u || nbits == 16u || nbits == 32u) && es <= 3u && sizeof(bt) * 8u <= nbits;

#if POSIT_BATCH_AVX2

	/// whether this processor runs the vector code
	inline bool available() noexcept {
		static const bool yes = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
		return yes;
	}

	// 2^e, |e| <= 1022
	constexpr double power_of_two(int e) noexcept { return std::bit_cast<double>(std::uint64_t(1023 + e) << 52); }

	// every value of up to 16 bits is a float
	template<unsigned nbits, unsigned es>
	inline constexpr bool fits_float = nbits <= 16u && posit_word::max_scale<nbits, es> <= 120;

	///////////////////////////////////////////////////////////////////
	///   decode

	/// The floats of all encodings of 8 bits, from the most negative one on
	template<unsigned es>
	struct floats_of_8_bits {
		alignas(64) float value[256];
		constexpr floats_of_8_bits() noexcept : value{} {
			for (int u = -128; u < 128; ++u) {
				const posit_word::word w = posit_word::word(std::uint8_t(u));
				value[128 + u] = u == -128 ? std::bit_cast<float>(0x7FC00000u) : u == 0 ? 0.0f : float(std::bit_cast<double>(posit_word::double_bits<8, es>(w)));
			}
		}
	};
	template<unsigned es> inline constexpr floats_of_8_bits<es> float_table{};

	/// eight encodings of at most 16 bits, sign-extended in 32-bit lanes, as floats. NaR is a NaN
	template<unsigned nbits, unsigned es>
	POSIT_AVX2_INLINE __m256 decode_ps(__m256i u) noexcept {
		static_assert(fits_float<nbits, es>, "decode_ps: not every value of this posit is a float");
		// The 256 floats take 1 KB of the first cache, and reading eight takes half the time of the code below. The
		// processor waits for the old value of the register a gather writes to. So it starts from a new one, which
		// gcc leaves out if it knows that the mask is complete
		if constexpr (nbits == 8u) {
			__m256i all = _mm256_set1_epi32(-1);
			__asm__("" : "+x"(all));
			return _mm256_mask_i32gather_ps(_mm256_setzero_ps(), float_table<es>.value + 128, u, _mm256_castsi256_ps(all), 4);
		}
		const __m256i x    = _mm256_slli_epi32(u, 32 - int(nbits));                // the sign on top
		const __m256i y    = _mm256_slli_epi32(_mm256_abs_epi32(x), 1);             // the magnitude, its regime on top
		const __m256i ones = _mm256_srai_epi32(y, 31);                              // -1 for a regime of ones
		// the regime as leading zeros; only the top nbits count, few enough for an exact float
		const __m256i z    = _mm256_and_si256(_mm256_xor_si256(y, ones), _mm256_set1_epi32(int(~0u << (32u - nbits))));
		const __m256i top  = _mm256_srli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(z)), 23);   // 158 - run
		const __m256i rest = _mm256_sllv_epi32(y, _mm256_sub_epi32(_mm256_set1_epi32(159), top)); // exponent and fraction
		const __m256i k    = _mm256_xor_si256(_mm256_sub_epi32(_mm256_set1_epi32(157), top), _mm256_xor_si256(ones, _mm256_set1_epi32(-1)));
		// exponent bits and fraction bits follow each other in both formats
		__m256i bits = _mm256_add_epi32(_mm256_slli_epi32(k, 23 + int(es)), _mm256_srli_epi32(rest, 9 - int(es)));
		bits = _mm256_add_epi32(bits, _mm256_set1_epi32(127 << 23));
		bits = _mm256_or_si256(bits, _mm256_and_si256(x, _mm256_set1_epi32(int(0x80000000u))));
		const __m256i special = _mm256_cmpeq_epi32(y, _mm256_setzero_si256());
		const __m256i zero_or_nan = _mm256_and_si256(_mm256_srai_epi32(x, 31), _mm256_set1_epi32(0x7FC00000));
		return _mm256_castsi256_ps(_mm256_blendv_epi8(bits, zero_or_nan, special));
	}

	// four regimes, left-aligned fields of exponent and fraction, and signs in 32-bit lanes as doubles;
	// a special lane is 0 or NaN, by its sign
	template<unsigned es>
	POSIT_AVX2_INLINE __m256d join_pd(__m128i k, __m128i rest, __m128i x, __m128i special) noexcept {
		__m256i bits = _mm256_add_epi64(_mm256_slli_epi64(_mm256_cvtepi32_epi64(k), 52 + int(es)), _mm256_slli_epi64(_mm256_cvtepu32_epi64(rest), 20 + int(es)));
		bits = _mm256_add_epi64(bits, _mm256_set1_epi64x(std::int64_t(1023) << 52));
		const __m256i wide = _mm256_cvtepi32_epi64(x);
		bits = _mm256_or_si256(bits, _mm256_and_si256(wide, _mm256_set1_epi64x(std::int64_t(std::uint64_t(1) << 63))));
		const __m256i zero_or_nan = _mm256_and_si256(wide, _mm256_set1_epi64x(std::int64_t(0x7FF8000000000000)));
		return _mm256_castsi256_pd(_mm256_blendv_epi8(bits, zero_or_nan, _mm256_cvtepi32_epi64(special)));
	}

	struct eight_doubles { __m256d lo, hi; };

	/// eight encodings of at most 32 bits, sign-extended in 32-bit lanes, as doubles. NaR is a NaN
	template<unsigned nbits, unsigned es>
	POSIT_AVX2_INLINE eight_doubles decode_pd(__m256i u) noexcept {
		if constexpr (fits_float<nbits, es>) {
			const __m256 f = decode_ps<nbits, es>(u);
			return { _mm256_cvtps_pd(_mm256_castps256_ps128(f)), _mm256_cvtps_pd(_mm256_extractf128_ps(f, 1)) };
		}
		else {
			static_assert(posit_word::fits_double<nbits, es>, "decode_pd: not every value of this posit is a double");
			const __m256i x    = _mm256_slli_epi32(u, 32 - int(nbits));
			const __m256i y    = _mm256_slli_epi32(_mm256_abs_epi32(x), 1);
			const __m256i ones = _mm256_srai_epi32(y, 31);
			__m256i z          = _mm256_xor_si256(y, ones);
			z = _mm256_andnot_si256(_mm256_srli_epi32(z, 1), z);                    // the leading bit alone near the top: no rounding up
			const __m256i top  = _mm256_srli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(z)), 23);
			const __m256i rest = _mm256_sllv_epi32(y, _mm256_sub_epi32(_mm256_set1_epi32(159), top));
			const __m256i k    = _mm256_xor_si256(_mm256_sub_epi32(_mm256_set1_epi32(157), top), _mm256_xor_si256(ones, _mm256_set1_epi32(-1)));
			// zero and NaR, whose rest and k mean nothing, get their value from here
			const __m256i special = _mm256_cmpeq_epi32(y, _mm256_setzero_si256());
			return { join_pd<es>(_mm256_castsi256_si128(k), _mm256_castsi256_si128(rest), _mm256_castsi256_si128(x), _mm256_castsi256_si128(special)),
			         join_pd<es>(_mm256_extracti128_si256(k, 1), _mm256_extracti128_si256(rest, 1), _mm256_extracti128_si256(x, 1), _mm256_extracti128_si256(special, 1)) };
		}
	}

	///////////////////////////////////////////////////////////////////
	///   encode

	/// Eight values rounded once to encodings, sign-extended in 32-bit lanes. A lane w holds a sign, a biased
	/// exponent and frac fraction bits, as a float does (frac = 23) or the upper half of a double
	/// (frac = 20); bits lost below it must have been collected into its lowest bit. Infinities and
	/// NaN become NaR.
	template<unsigned nbits, unsigned es, int frac>
	POSIT_AVX2_INLINE __m256i encode_words(__m256i w) noexcept {
		static_assert(nbits <= 16u, "encode_words: a 32-bit lane holds too few bits to round to this posit");
		constexpr int bias  = (frac == 23) ? 127 : 1023;
		constexpr int limit = int(posit_word::max_scale<nbits, es>);
		const __m256i sign = _mm256_srai_epi32(w, 31);
		const __m256i size = _mm256_and_si256(w, _mm256_set1_epi32(0x7FFFFFFF));
		// scale and fraction as one fixed-point number, held inside [minpos, maxpos]
		__m256i g = _mm256_sub_epi32(size, _mm256_set1_epi32(bias << frac));
		g = _mm256_min_epi32(_mm256_max_epi32(g, _mm256_set1_epi32(-(limit << frac))), _mm256_set1_epi32(limit << frac));
		const __m256i k     = _mm256_srai_epi32(g, frac + int(es));
		const __m256i zeros = _mm256_srai_epi32(g, 31);                             // -1 for a regime of zeros
		const __m256i t     = _mm256_xor_si256(k, zeros);
		// the first regime bit and its complement, exponent and fraction; the arithmetic shift repeats the regime bit
		const __m256i v = _mm256_or_si256(_mm256_srli_epi32(_mm256_slli_epi32(g, 32 - frac - int(es)), 2),
			_mm256_xor_si256(_mm256_set1_epi32(int(0x80000000u)), _mm256_and_si256(zeros, _mm256_set1_epi32(int(0xC0000000u)))));
		__m256i r = _mm256_srav_epi32(v, _mm256_add_epi32(t, _mm256_set1_epi32(33 - int(nbits))));
		const __m256i rest = _mm256_sllv_epi32(v, _mm256_sub_epi32(_mm256_set1_epi32(int(nbits) - 1), t));   // its low bits are 0
		// up when rest + (r & 1) > 2^31, compared unsigned
		const __m256i odd  = _mm256_and_si256(r, _mm256_set1_epi32(1));
		const __m256i up   = _mm256_cmpgt_epi32(_mm256_xor_si256(_mm256_add_epi32(rest, odd), _mm256_set1_epi32(int(0x80000000u))), _mm256_setzero_si256());
		r = _mm256_and_si256(_mm256_sub_epi32(r, up), _mm256_set1_epi32(int(posit_word::maxpos<nbits>)));
		r = _mm256_sub_epi32(_mm256_xor_si256(r, sign), sign);
		r = _mm256_andnot_si256(_mm256_cmpeq_epi32(size, _mm256_setzero_si256()), r);
		const __m256i nan = _mm256_cmpgt_epi32(size, _mm256_set1_epi32(((2 * bias + 1) << frac) - 1));
		return _mm256_blendv_epi8(r, _mm256_set1_epi32(-int(posit_word::nar<nbits>)), nan);
	}

	/// eight floats, rounded once to encodings of at most 16 bits in 32-bit lanes
	template<unsigned nbits, unsigned es>
	POSIT_AVX2_INLINE __m256i encode_ps(__m256 f) noexcept { return encode_words<nbits, es, 23>(_mm256_castps_si256(f)); }

	/// four doubles, rounded once to encodings of 32 bits
	template<unsigned nbits, unsigned es>
	POSIT_AVX2_INLINE __m128i encode_four(__m256d d) noexcept {
		static_assert(nbits == 32u);
		constexpr double largest = power_of_two(int(posit_word::max_scale<nbits, es>));
		const __m256d size = _mm256_andnot_pd(_mm256_set1_pd(-0.0), d);
		const __m256d held = _mm256_min_pd(_mm256_max_pd(size, _mm256_set1_pd(1.0 / largest)), _mm256_set1_pd(largest));
		const __m256i g    = _mm256_sub_epi64(_mm256_castpd_si256(held), _mm256_set1_epi64x(std::int64_t(1023) << 52));
		// AVX2 has no arithmetic shift of 64-bit lanes: the upper halves give the regime and its sign
		const __m256i upper = _mm256_srai_epi32(g, 31);
		const __m256i zeros = _mm256_shuffle_epi32(upper, 0xF5);
		const __m256i t     = _mm256_srli_epi64(_mm256_xor_si256(_mm256_srai_epi32(g, 20 + int(es)), upper), 32);
		const __m256i v = _mm256_or_si256(_mm256_srli_epi64(_mm256_slli_epi64(g, 12 - int(es)), 2),
			_mm256_xor_si256(_mm256_set1_epi64x(std::int64_t(std::uint64_t(1) << 63)), _mm256_and_si256(zeros, _mm256_set1_epi64x(std::int64_t(std::uint64_t(3) << 62)))));
		const __m256i flip  = _mm256_xor_si256(zeros, _mm256_set1_epi64x(-1));      // v's sign bit, repeated
		__m256i r = _mm256_xor_si256(_mm256_srlv_epi64(_mm256_xor_si256(v, flip), _mm256_add_epi64(t, _mm256_set1_epi64x(65 - int(nbits)))), flip);
		const __m256i rest  = _mm256_sllv_epi64(v, _mm256_sub_epi64(_mm256_set1_epi64x(int(nbits) - 1), t));
		const __m256i odd   = _mm256_and_si256(r, _mm256_set1_epi64x(1));
		const __m256i up    = _mm256_cmpgt_epi64(_mm256_xor_si256(_mm256_add_epi64(rest, odd), _mm256_set1_epi64x(std::int64_t(std::uint64_t(1) << 63))), _mm256_setzero_si256());
		r = _mm256_and_si256(_mm256_sub_epi64(r, up), _mm256_set1_epi64x(std::int64_t(posit_word::maxpos<nbits>)));
		const __m256i sign  = _mm256_srai_epi32(_mm256_castpd_si256(d), 31);        // in the upper halves
		r = _mm256_andnot_si256(_mm256_castpd_si256(_mm256_cmp_pd(size, _mm256_setzero_pd(), _CMP_EQ_OQ)), r);
		const __m256d nan   = _mm256_cmp_pd(size, _mm256_set1_pd(1.7976931348623157e308), _CMP_NLE_UQ);
		r = _mm256_blendv_epi8(r, _mm256_set1_epi64x(std::int64_t(posit_word::nar<nbits>)), _mm256_castpd_si256(nan));
		// the lower halves of r, and the upper halves of sign
		const __m128i low = _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(_mm256_castsi256_si128(r)), _mm_castsi128_ps(_mm256_extracti128_si256(r, 1)), 0x88));
		const __m128i s   = _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(_mm256_castsi256_si128(sign)), _mm_castsi128_ps(_mm256_extracti128_si256(sign, 1)), 0xDD));
		return _mm_sub_epi32(_mm_xor_si128(low, s), s);
	}

	/// eight doubles, rounded once to encodings in 32-bit lanes
	template<unsigned nbits, unsigned es>
	POSIT_AVX2_INLINE __m256i encode_pd(__m256d lo, __m256d hi) noexcept {
		if constexpr (nbits <= 16u) {
			// the upper halves carry 20 fraction bits, and the lower ones a sticky bit
			const __m256 a = _mm256_castpd_ps(lo), b = _mm256_castpd_ps(hi);
			const __m256i upper  = _mm256_castps_si256(_mm256_shuffle_ps(a, b, 0xDD));
			const __m256i lower  = _mm256_castps_si256(_mm256_shuffle_ps(a, b, 0x88));
			const __m256i sticky = _mm256_andnot_si256(_mm256_cmpeq_epi32(lower, _mm256_setzero_si256()), _mm256_set1_epi32(1));
			const __m256i r = encode_words<nbits, es, 20>(_mm256_or_si256(upper, sticky));
			return _mm256_permute4x64_epi64(r, 0xD8);
		}
		else {
			const __m128i below = encode_four<nbits, es>(lo), above = encode_four<nbits, es>(hi);
			return _mm256_inserti128_si256(_mm256_castsi128_si256(below), above, 1);
		}
	}

	///////////////////////////////////////////////////////////////////
	///   memory

	/// eight encodings from memory, sign-extended to 32-bit lanes
	template<unsigned nbits>
	POSIT_AVX2_INLINE __m256i load_encodings(const void* p) noexcept {
		if constexpr (nbits == 8u) return _mm256_cvtepi8_epi32(_mm_loadl_epi64(static_cast<const __m128i*>(p)));
		else if constexpr (nbits == 16u) return _mm256_cvtepi16_epi32(_mm_loadu_si128(static_cast<const __m128i*>(p)));
		else return _mm256_loadu_si256(static_cast<const __m256i*>(p));
	}
	/// the low nbits of eight 32-bit lanes to memory. The lanes hold sign-extended encodings
	template<unsigned nbits>
	POSIT_AVX2_INLINE void store_encodings(void* p, __m256i u) noexcept {
		if constexpr (nbits == 32u) _mm256_storeu_si256(static_cast<__m256i*>(p), u);
		else {
			const __m128i half = _mm_packs_epi32(_mm256_castsi256_si128(u), _mm256_extracti128_si256(u, 1));
			if constexpr (nbits == 16u) _mm_storeu_si128(static_cast<__m128i*>(p), half);
			else _mm_storel_epi64(static_cast<__m128i*>(p), _mm_packs_epi16(half, half));
		}
	}

	///////////////////////////////////////////////////////////////////
	///   lanes of native numbers

	// The compiler may fuse a product into a later addition, which is one rounding less than error terms
	// are computed for. This keeps it from looking through
	POSIT_AVX2_INLINE __m256 opaque(__m256 x) noexcept { __asm__("" : "+x"(x)); return x; }
	POSIT_AVX2_INLINE __m256d opaque(__m256d x) noexcept { __asm__("" : "+x"(x)); return x; }

	struct single_lanes {
		using Real = float;
		using V = __m256;
		static constexpr std::size_t W = 8;
		static constexpr Real unit = 5.9604644775390625e-8f;      // 2^-24, the largest relative rounding error
		POSIT_AVX2_INLINE static V load(const Real* p) noexcept { return _mm256_loadu_ps(p); }
		POSIT_AVX2_INLINE static void store(Real* p, V v) noexcept { _mm256_storeu_ps(p, v); }
		POSIT_AVX2_INLINE static V all(const Real* p) noexcept { return _mm256_broadcast_ss(p); }
		POSIT_AVX2_INLINE static V zero() noexcept { return _mm256_setzero_ps(); }
		POSIT_AVX2_INLINE static V add(V a, V b) noexcept { return _mm256_add_ps(a, b); }
		POSIT_AVX2_INLINE static V sub(V a, V b) noexcept { return _mm256_sub_ps(a, b); }
		POSIT_AVX2_INLINE static V mul(V a, V b) noexcept { return opaque(_mm256_mul_ps(a, b)); }
		POSIT_AVX2_INLINE static V div(V a, V b) noexcept { return _mm256_div_ps(a, b); }
		POSIT_AVX2_INLINE static V sqrt(V a) noexcept { return _mm256_sqrt_ps(a); }
		POSIT_AVX2_INLINE static V fma(V a, V b, V c) noexcept { return _mm256_fmadd_ps(a, b, c); }
		POSIT_AVX2_INLINE static V fms(V a, V b, V c) noexcept { return _mm256_fmsub_ps(a, b, c); }
		POSIT_AVX2_INLINE static V fnma(V a, V b, V c) noexcept { return _mm256_fnmadd_ps(a, b, c); }
		POSIT_AVX2_INLINE static V flip(V a, V sign) noexcept { return _mm256_xor_ps(a, _mm256_and_ps(sign, _mm256_set1_ps(-0.0f))); }
		POSIT_AVX2_INLINE static V to_odd(V t, V e) noexcept {
			const __m256i bits  = _mm256_castps_si256(t), one = _mm256_set1_epi32(1);
			const __m256i even  = _mm256_sub_epi32(_mm256_and_si256(bits, one), one);
			const __m256i step  = _mm256_or_si256(_mm256_srai_epi32(_mm256_castps_si256(_mm256_xor_ps(t, e)), 31), one);
			const __m256i moved = _mm256_and_si256(even, _mm256_castps_si256(_mm256_cmp_ps(e, _mm256_setzero_ps(), _CMP_NEQ_OQ)));
			return _mm256_castsi256_ps(_mm256_add_epi32(bits, _mm256_and_si256(step, moved)));
		}
	};
	struct double_lanes {
		using Real = double;
		using V = __m256d;
		static constexpr std::size_t W = 4;
		static constexpr Real unit = 1.1102230246251565e-16;      // 2^-53
		POSIT_AVX2_INLINE static V load(const Real* p) noexcept { return _mm256_loadu_pd(p); }
		POSIT_AVX2_INLINE static void store(Real* p, V v) noexcept { _mm256_storeu_pd(p, v); }
		POSIT_AVX2_INLINE static V all(const Real* p) noexcept { return _mm256_broadcast_sd(p); }
		POSIT_AVX2_INLINE static V zero() noexcept { return _mm256_setzero_pd(); }
		POSIT_AVX2_INLINE static V add(V a, V b) noexcept { return _mm256_add_pd(a, b); }
		POSIT_AVX2_INLINE static V sub(V a, V b) noexcept { return _mm256_sub_pd(a, b); }
		POSIT_AVX2_INLINE static V mul(V a, V b) noexcept { return opaque(_mm256_mul_pd(a, b)); }
		POSIT_AVX2_INLINE static V div(V a, V b) noexcept { return _mm256_div_pd(a, b); }
		POSIT_AVX2_INLINE static V sqrt(V a) noexcept { return _mm256_sqrt_pd(a); }
		POSIT_AVX2_INLINE static V fma(V a, V b, V c) noexcept { return _mm256_fmadd_pd(a, b, c); }
		POSIT_AVX2_INLINE static V fms(V a, V b, V c) noexcept { return _mm256_fmsub_pd(a, b, c); }
		POSIT_AVX2_INLINE static V fnma(V a, V b, V c) noexcept { return _mm256_fnmadd_pd(a, b, c); }
		POSIT_AVX2_INLINE static V flip(V a, V sign) noexcept { return _mm256_xor_pd(a, _mm256_and_pd(sign, _mm256_set1_pd(-0.0))); }
		POSIT_AVX2_INLINE static V to_odd(V t, V e) noexcept {
			const __m256i bits  = _mm256_castpd_si256(t), one = _mm256_set1_epi64x(1);
			const __m256i even  = _mm256_sub_epi64(_mm256_and_si256(bits, one), one);
			const __m256i step  = _mm256_or_si256(_mm256_cmpgt_epi64(_mm256_setzero_si256(), _mm256_castpd_si256(_mm256_xor_pd(t, e))), one);
			const __m256i moved = _mm256_and_si256(even, _mm256_castpd_si256(_mm256_cmp_pd(e, _mm256_setzero_pd(), _CMP_NEQ_OQ)));
			return _mm256_castsi256_pd(_mm256_add_epi64(bits, _mm256_and_si256(step, moved)));
		}
	};
	template<typename Real>
	using lanes_of = std::conditional_t<std::is_same_v<Real, float>, single_lanes, double_lanes>;

	/// s += x, and the rounding error of this addition, exactly (Knuth's TwoSum)
	template<typename L>
	POSIT_AVX2_INLINE typename L::V add_exactly(typename L::V& s, typename L::V x) noexcept {
		const typename L::V t = L::add(s, x);
		const typename L::V z = L::sub(t, s);
		const typename L::V e = L::add(L::sub(s, L::sub(t, z)), L::sub(x, z));
		s = t;
		return e;
	}

	/// eight encodings from memory as native lanes, and eight results back
	template<unsigned nbits, unsigned es, typename L>
	struct eight {
		using V = typename L::V;
		static constexpr std::size_t parts = 8u / L::W;
		V v[parts];
		POSIT_AVX2_INLINE static eight load(const void* p) noexcept {
			const __m256i u = load_encodings<nbits>(p);
			if constexpr (parts == 1u) return { { decode_ps<nbits, es>(u) } };
			else { const eight_doubles d = decode_pd<nbits, es>(u); return { { d.lo, d.hi } }; }
		}
		POSIT_AVX2_INLINE void store(void* p) const noexcept {
			if constexpr (parts == 1u) store_encodings<nbits>(p, encode_ps<nbits, es>(v[0]));
			else store_encodings<nbits>(p, encode_pd<nbits, es>(v[0], v[1]));
		}
		/// eight native numbers from and to memory
		POSIT_AVX2_INLINE static eight from(const typename L::Real* p) noexcept {
			if constexpr (parts == 1u) return { { L::load(p) } };
			else return { { L::load(p), L::load(p + L::W) } };
		}
		POSIT_AVX2_INLINE void to(typename L::Real* p) const noexcept {
			L::store(p, v[0]);
			if constexpr (parts == 2u) L::store(p + L::W, v[1]);
		}
		POSIT_AVX2_INLINE eight_doubles magnitudes() const noexcept {
			const __m256d sign = _mm256_set1_pd(-0.0);
			if constexpr (parts == 1u) return { _mm256_andnot_pd(sign, _mm256_cvtps_pd(_mm256_castps256_ps128(v[0]))), _mm256_andnot_pd(sign, _mm256_cvtps_pd(_mm256_extractf128_ps(v[0], 1))) };
			else return { _mm256_andnot_pd(sign, v[0]), _mm256_andnot_pd(sign, v[1]) };
		}
	};

#endif // POSIT_BATCH_AVX2

}}} // namespace sw::universal::posit_batch
