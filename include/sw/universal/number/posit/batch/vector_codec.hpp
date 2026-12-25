#pragma once
// vector_codec.hpp: many posits at once to and from float and double, with AVX2
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// On 8 lanes of 32 bits or 4 of 64. AVX2 has no count of leading zeros, so the length of the regime is read
// from the exponent of an integer converted to a float. To round, a number that depends on the sign and the
// exponent is added, and the lowest bits of the sum are the encoding: see posit_native.hpp. The functions
// carry a target attribute, so a program built without -mavx2 can hold them; callers ask available() first.
// Results are bit for bit those of the scalar conversions.
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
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
#if defined(__AVX2__) && defined(__FMA__)
		return true;
#else
		static const bool yes = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
		return yes;
#endif
	}

	// 2^e, |e| <= 1022
	constexpr double power_of_two(int e) noexcept { return std::bit_cast<double>(std::uint64_t(1023 + e) << 52); }

	// every value of up to 16 bits is a float
	template<unsigned nbits, unsigned es>
	inline constexpr bool fits_float = nbits <= 16u && posit_word::max_scale<nbits, es> <= 120;

	///////////////////////////////////////////////////////////////////
	///   table look-ups

	// The processor waits for the old value of the register a gather writes to. So it gets a new one, which gcc
	// leaves out if it knows that the mask is complete
	POSIT_AVX2_INLINE __m256i complete_mask() noexcept {
		__m256i all = _mm256_set1_epi32(-1);
		__asm__("" : "+x"(all));
		return all;
	}
	/// table[index] for 8 floats, or for 4 doubles by 64-bit indices
	POSIT_AVX2_INLINE __m256 look_up(const float* table, __m256i index) noexcept {
		return _mm256_mask_i32gather_ps(_mm256_setzero_ps(), table, index, _mm256_castsi256_ps(complete_mask()), 4);
	}
	POSIT_AVX2_INLINE __m256d look_up(const double* table, __m256i index) noexcept {
		return _mm256_mask_i64gather_pd(_mm256_setzero_pd(), table, index, _mm256_castsi256_pd(complete_mask()), 8);
	}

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

	// Reading by a conversion: with z = min(m, 2^(nbits-1) - m) for the encoding m of a magnitude, and F the bits of z
	// as a float, the bits of the value are those of 1.0 plus or minus (top - (F << es)), plus from 1 on. The exponent
	// of z counts the regime, and the fraction of z continues that of the value, where it borrows for m > z.
	// Here for encodings in the upper half of a 32-bit lane
	template<unsigned es> inline constexpr std::uint32_t top_of_floats = std::uint32_t(127 + 30) << (23u + es);

	/// eight encodings of at most 16 bits, sign-extended in 32-bit lanes, as floats. NaR is a NaN
	template<unsigned nbits, unsigned es>
	POSIT_AVX2_INLINE __m256 decode_ps(__m256i u) noexcept {
		static_assert(fits_float<nbits, es>, "decode_ps: not every value of this posit is a float");
		// the 256 floats take 1 KB of the first cache, and reading eight takes half the time of the code below
		if constexpr (nbits == 8u) return look_up(float_table<es>.value + 128, u);
		else {
			const __m256i sign = _mm256_set1_epi32(int(0x80000000u)), half = _mm256_set1_epi32(1 << 30);
			const __m256i x = _mm256_slli_epi32(u, 32 - int(nbits));
			const __m256i w = _mm256_sub_epi32(_mm256_abs_epi32(x), half);
			const __m256i z = _mm256_sub_epi32(half, _mm256_abs_epi32(w));
			const __m256i d = _mm256_sub_epi32(_mm256_set1_epi32(int(top_of_floats<es>)), _mm256_slli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(z)), int(es)));
			__m256i bits = _mm256_add_epi32(_mm256_set1_epi32(127 << 23), _mm256_sign_epi32(d, w));
			bits = _mm256_or_si256(_mm256_sign_epi32(bits, z), _mm256_and_si256(x, sign));      // z is 0 for zero and for NaR
			return _mm256_castsi256_ps(_mm256_or_si256(bits, _mm256_cmpeq_epi32(x, sign)));
		}
	}

	/// Eight encodings of 32 bits as the upper and the lower halves of doubles. m: their magnitudes; zero_apart: m may be 0
	struct double_halves { __m256i upper, lower; };
	template<unsigned es, bool zero_apart>
	POSIT_AVX2_INLINE double_halves read_words(__m256i m) noexcept {
		const __m256i y    = _mm256_add_epi32(m, m);                                // the regime on top
		const __m256i ones = _mm256_srai_epi32(y, 31);                              // -1 for a regime of ones
		__m256i z          = _mm256_xor_si256(y, ones);
		z = _mm256_andnot_si256(_mm256_srli_epi32(z, 1), z);                        // the leading bit alone near the top: no rounding up
		const __m256i top  = _mm256_srli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(z)), 23);   // 158 - run
		const __m256i rest = _mm256_sllv_epi32(y, _mm256_sub_epi32(_mm256_set1_epi32(159), top)); // exponent and fraction
		const __m256i k    = _mm256_xor_si256(_mm256_sub_epi32(top, _mm256_set1_epi32(158)), ones);
		// exponent bits and fraction bits follow each other in both formats
		__m256i upper = _mm256_add_epi32(_mm256_slli_epi32(k, 20 + int(es)), _mm256_srli_epi32(rest, 12 - int(es)));
		upper = _mm256_add_epi32(upper, _mm256_set1_epi32(1023 << 20));
		if constexpr (zero_apart) upper = _mm256_sign_epi32(upper, m);
		return { upper, _mm256_slli_epi32(rest, 20 + int(es)) };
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
			const __m256i sign = _mm256_set1_epi32(int(0x80000000u));
			const __m256i x = _mm256_slli_epi32(_mm256_permute4x64_epi64(u, 0xD8), 32 - int(nbits));   // for the unpacking below
			const double_halves d = read_words<es, true>(_mm256_abs_epi32(x));
			const __m256i upper = _mm256_or_si256(_mm256_or_si256(d.upper, _mm256_and_si256(x, sign)), _mm256_cmpeq_epi32(x, sign));
			return { _mm256_castsi256_pd(_mm256_unpacklo_epi32(d.lower, upper)), _mm256_castsi256_pd(_mm256_unpackhi_epi32(d.lower, upper)) };
		}
	}

	///////////////////////////////////////////////////////////////////
	///   encode

	// whether the sums, products and quotients of these posits are floats that can be rounded by an addition
	template<unsigned nbits, unsigned es>
	inline constexpr bool float_lanes = nbits <= 16u && 2u * posit_word::max_scale<nbits, es> <= 126u;

	/// What to add to a native number, by its sign and exponent, so that the lowest bits of the sum are its encoding,
	/// rounded once. This is rounding_table of posit_native.hpp for floats, and for doubles of any size: where all
	/// numbers of a binade have one encoding, the addend is a NaN that carries it, and the sum keeps it.
	/// Zero and the numbers below the normal ones share an entry. It is for zero, or with tiny for those numbers
	template<unsigned nbits, unsigned es, typename Real, bool tiny>
	struct addend_table {
		using word = posit_word::word;
		static constexpr int mantissa = std::numeric_limits<Real>::digits - 1, bias = std::numeric_limits<Real>::max_exponent - 1;
		static constexpr int binades  = 2 * (bias + 1);
		using Bits = std::conditional_t<sizeof(Real) == 4u, std::uint32_t, std::uint64_t>;
		alignas(64) Real addend[2 * binades];

		constexpr addend_table() noexcept : addend{} {
			constexpr int limit = int(posit_word::max_scale<nbits, es>);
			constexpr word one  = word(1) << 62;
			for (int exponent = 0; exponent < binades; ++exponent) {
				const int e = exponent - bias;
				word first = 0;            // the encoding that a sum with the mantissa 1.5 stands for
				int  unit  = 1 - bias;     // the logarithm of the spacing
				bool alone = false;        // one encoding for the whole binade
				if (exponent == binades - 1) { alone = true; first = posit_word::nar<nbits>; }
				else if (e >= limit) { alone = true; first = posit_word::maxpos<nbits>; }
				else if (exponent == 0) { alone = tiny; first = tiny ? 1u : 0u; }
				else if (e < -limit) { alone = true; first = 1u; }
				else {
					const word at = posit_word::encode<nbits, es>(e, posit_word::sword(one));
					const int  k  = e >> es;
					const int  f  = int(nbits) - 3 - int(es) - (k ^ (k >> 31));   // the fraction bits
					if (f >= 0) { unit = e - f; first = at - (word(1) << f); }
					else {
						// posits are powers of two, further apart: either one encoding for the whole binade, or 2^e is
						// halfway between two of them
						const word above = posit_word::encode<nbits, es>(e, posit_word::sword(one + 1u));
						const word below = posit_word::encode<nbits, es>(e - 1, posit_word::sword(one + (one - 1u)));
						unit  = above != below ? e + 1 : e + 2;
						first = below;
					}
				}
				const Bits start = alone ? std::bit_cast<Bits>(std::numeric_limits<Real>::quiet_NaN())
				                         : Bits((Bits(unit + mantissa + bias) << mantissa) + (Bits(1) << (mantissa - 1)));
				addend[exponent]           = std::bit_cast<Real>(Bits(start + first));
				addend[exponent + binades] = std::bit_cast<Real>(Bits(alone ? start + ((word(0) - first) & posit_word::mask<nbits>) : start - first));
			}
		}
	};
	template<unsigned nbits, unsigned es, typename Real, bool tiny>
	inline constexpr addend_table<nbits, es, Real, tiny> addends{};

	// addend + x, where the addend of a NaN decides, as it holds the encoding of NaR. Of two NaN the processor returns the
	// first, but compilers exchange operands, and clang's assembler does even that to save a byte. So a NaN is replaced by
	// infinity: a minimum returns the second operand if one of them is a NaN
	POSIT_AVX2_INLINE __m256 add_to_addend(__m256 addend, __m256 x) noexcept { return _mm256_add_ps(addend, _mm256_min_ps(x, _mm256_set1_ps(std::numeric_limits<float>::infinity()))); }
	POSIT_AVX2_INLINE __m256d add_to_addend(__m256d addend, __m256d x) noexcept { return _mm256_add_pd(addend, _mm256_min_pd(x, _mm256_set1_pd(std::numeric_limits<double>::infinity()))); }

	// the sum of any native number and its addend, or 0 for 0
	template<unsigned nbits, unsigned es>
	POSIT_AVX2_INLINE __m256 encoding_of(__m256 f) noexcept {
		const __m256 t = add_to_addend(look_up(addends<nbits, es, float, true>.addend, _mm256_srli_epi32(_mm256_castps_si256(f), 23)), f);
		return _mm256_andnot_ps(_mm256_cmp_ps(f, _mm256_setzero_ps(), _CMP_EQ_OQ), t);
	}
	template<unsigned nbits, unsigned es>
	POSIT_AVX2_INLINE __m256d encoding_of(__m256d d) noexcept {
		const __m256d t = add_to_addend(look_up(addends<nbits, es, double, true>.addend, _mm256_srli_epi64(_mm256_castpd_si256(d), 52)), d);
		return _mm256_andnot_pd(_mm256_cmp_pd(d, _mm256_setzero_pd(), _CMP_EQ_OQ), t);
	}
	// the lowest nbits of 32-bit lanes, sign-extended
	template<unsigned nbits>
	POSIT_AVX2_INLINE __m256i extended(__m256i u) noexcept {
		if constexpr (nbits == 32u) return u;
		else return _mm256_srai_epi32(_mm256_slli_epi32(u, 32 - int(nbits)), 32 - int(nbits));
	}

	/// eight doubles, rounded once to encodings, sign-extended in 32-bit lanes. Infinities and NaN become NaR
	template<unsigned nbits, unsigned es>
	POSIT_AVX2_INLINE __m256i encode_pd(__m256d lo, __m256d hi) noexcept {
		const __m256 low_halves = _mm256_shuffle_ps(_mm256_castpd_ps(encoding_of<nbits, es>(lo)), _mm256_castpd_ps(encoding_of<nbits, es>(hi)), 0x88);
		return extended<nbits>(_mm256_permute4x64_epi64(_mm256_castps_si256(low_halves), 0xD8));
	}

	/// eight floats, rounded once to encodings of at most 16 bits, sign-extended in 32-bit lanes
	template<unsigned nbits, unsigned es>
	POSIT_AVX2_INLINE __m256i encode_ps(__m256 f) noexcept {
		static_assert(nbits <= 16u, "encode_ps: a float holds too few bits to round to this posit");
		if constexpr (float_lanes<nbits, es>) return extended<nbits>(_mm256_castps_si256(encoding_of<nbits, es>(f)));
		else return encode_pd<nbits, es>(_mm256_cvtps_pd(_mm256_castps256_ps128(f)), _mm256_cvtps_pd(_mm256_extractf128_ps(f, 1)));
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
		// a mask of ones where two numbers differ; a NaN does not count
		POSIT_AVX2_INLINE static __m256i differ(V a, V b) noexcept { return _mm256_castps_si256(_mm256_cmp_ps(a, b, _CMP_NEQ_OQ)); }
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
		POSIT_AVX2_INLINE static __m256i differ(V a, V b) noexcept { return _mm256_castpd_si256(_mm256_cmp_pd(a, b, _CMP_NEQ_OQ)); }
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
