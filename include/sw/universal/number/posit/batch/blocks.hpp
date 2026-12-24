#pragma once
// blocks.hpp: a whole register of encodings as native lanes, and back by one addition
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// Work in progress. To round, a number that depends on the sign and the exponent is added: the lowest bits
// of the sum are the encoding (see posit_native.hpp). To read, the integer z = min(m, 2^(nbits-1) - m) of a
// magnitude m is converted to a float: up to a shift by es, a constant and a sign, the bits of that float are
// the bits of the value.
#include <cstddef>
#include <cstdint>
#include <universal/number/posit/posit_native.hpp>
#include <universal/number/posit/batch/vector_codec.hpp>

namespace sw { namespace universal { namespace posit_batch {

#if POSIT_BATCH_AVX2

	// A gather waits for the old value of the register it writes to, so it gets a new one. The compiler leaves
	// that out if it knows that the mask is complete
	POSIT_AVX2_INLINE __m256i complete_mask() noexcept { __m256i m = _mm256_set1_epi32(-1); __asm__("" : "+x"(m)); return m; }
	POSIT_AVX2_INLINE __m256 look_up(const float* table, __m256i index) noexcept { return _mm256_mask_i32gather_ps(_mm256_setzero_ps(), table, index, _mm256_castsi256_ps(complete_mask()), 4); }
	POSIT_AVX2_INLINE __m256d look_up(const double* table, __m256i index) noexcept { return _mm256_mask_i64gather_pd(_mm256_setzero_pd(), table, index, _mm256_castsi256_pd(complete_mask()), 8); }

	/// What to add to a float, by its sign and exponent: posit_native::rounding_table for floats. Where a whole
	/// binade has one encoding, and for infinities and NaN, it is a NaN that carries the encoding: the sum keeps it
	template<unsigned nbits, unsigned es>
	struct float_rounding_table {
		alignas(64) float addend[512];
		constexpr float_rounding_table() noexcept : addend{} {
			constexpr int limit = int(posit_word::max_scale<nbits, es>);
			constexpr posit_word::word one = posit_word::word(1) << 62;
			for (int exponent = 0; exponent < 256; ++exponent) {
				const int e = exponent - 127;
				std::uint32_t first = 0;
				int unit = -100;             // zero: the sum is the addend
				bool constant = false;
				if (exponent == 255) { constant = true; first = std::uint32_t(posit_word::nar<nbits>); }
				else if (e >= limit) { constant = true; first = std::uint32_t(posit_word::maxpos<nbits>); }
				else if (exponent != 0 && e < -limit) { constant = true; first = 1u; }
				else if (exponent != 0) {
					const posit_word::word at = posit_word::encode<nbits, es>(e, posit_word::sword(one));
					const int k = e >> es, f = int(nbits) - 3 - int(es) - (k ^ (k >> 31));   // the fraction bits
					if (f >= 0) { unit = e - f; first = std::uint32_t(at) - (1u << f); }
					else {
						const posit_word::word above = posit_word::encode<nbits, es>(e, posit_word::sword(one + 1u));
						const posit_word::word below = posit_word::encode<nbits, es>(e - 1, posit_word::sword(one + (one - 1u)));
						unit  = above != below ? e + 1 : e + 2;
						first = std::uint32_t(below);
					}
				}
				const std::uint32_t minus = (0u - first) & std::uint32_t(posit_word::mask<nbits>);
				const std::uint32_t start = constant ? 0x7FC00000u : (std::uint32_t(unit + 23 + 127) << 23) + (1u << 22);
				addend[exponent]       = std::bit_cast<float>(start + first);
				addend[exponent + 256] = std::bit_cast<float>(constant ? start + minus : start - first);
			}
		}
	};
	template<unsigned nbits, unsigned es> inline constexpr float_rounding_table<nbits, es> float_rounding{};

	template<unsigned nbits, unsigned es>
	POSIT_AVX2_INLINE __m256 addend_of(__m256 s) noexcept { return look_up(float_rounding<nbits, es>.addend, _mm256_srli_epi32(_mm256_castps_si256(s), 23)); }
	template<unsigned nbits, unsigned es>
	POSIT_AVX2_INLINE __m256d addend_of(__m256d s) noexcept { return look_up(posit_native::rounding<nbits, es>.addend, _mm256_srli_epi64(_mm256_castpd_si256(s), 52)); }

	// q > 0, whose exact value lies on the side of rest: an odd number between the two, as good as the exact one
	// for a second rounding. The lowest bits of q may change as well
	POSIT_AVX2_INLINE __m256 odd(__m256 q, __m256 rest) noexcept {
		const __m256i r = _mm256_castps_si256(rest);
		return _mm256_castsi256_ps(_mm256_or_si256(_mm256_add_epi32(_mm256_castps_si256(q), _mm256_srai_epi32(r, 31)), _mm256_min_epu32(r, _mm256_set1_epi32(1))));
	}
	POSIT_AVX2_INLINE __m256d odd(__m256d q, __m256d rest) noexcept {
		const __m256i r = _mm256_castpd_si256(rest);
		return _mm256_castsi256_pd(_mm256_or_si256(_mm256_sub_epi64(_mm256_castpd_si256(q), _mm256_srli_epi64(r, 63)), _mm256_srli_epi64(r, 61)));
	}
	// the same for q of any sign: the sign of rest counts away from zero
	POSIT_AVX2_INLINE __m256 odd_signed(__m256 q, __m256 rest) noexcept { return odd(q, _mm256_castsi256_ps(_mm256_sign_epi32(_mm256_castps_si256(rest), _mm256_castps_si256(q)))); }
	POSIT_AVX2_INLINE __m256d odd_signed(__m256d q, __m256d rest) noexcept { return odd(q, _mm256_castsi256_pd(_mm256_sign_epi32(_mm256_castpd_si256(rest), _mm256_castpd_si256(q)))); }

	/// 32 bytes of encodings in native lanes, in the order that costs least
	template<unsigned nbits, unsigned es> struct block;

	// 16 bits: the encodings of even and of odd index in floats
	template<unsigned es>
	struct block<16u, es> {
		static_assert(es <= 2u, "block: products of these posits are no floats");
		using L = single_lanes;
		using V = __m256;
		static constexpr std::size_t size = 16, parts = 2;
		V v[parts];
		/// the magnitudes m of encodings x. With zero as minpos, or the values with signs and zeros
		template<bool magnitude>
		POSIT_AVX2_INLINE static block read(__m256i x, __m256i m) noexcept {
			const __m256i half = _mm256_set1_epi16(0x4000), upper = _mm256_set1_epi32(int(0xFFFF0000u));
			const __m256i w = _mm256_sub_epi16(m, half);
			__m256i z = _mm256_sub_epi16(half, _mm256_abs_epi16(w));
			if constexpr (magnitude) z = _mm256_max_epi16(z, _mm256_set1_epi16(1));
			const __m256i z0 = _mm256_slli_epi32(z, 16), z1 = _mm256_and_si256(z, upper);
			const __m256i top = _mm256_set1_epi32(int(std::uint32_t(127 + 30) << (23u + es))), one = _mm256_set1_epi32(127 << 23);
			const __m256i d0 = _mm256_sub_epi32(top, _mm256_slli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(z0)), int(es)));
			const __m256i d1 = _mm256_sub_epi32(top, _mm256_slli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(z1)), int(es)));
			__m256i v0 = _mm256_add_epi32(one, _mm256_sign_epi32(d0, _mm256_slli_epi32(w, 16)));
			__m256i v1 = _mm256_add_epi32(one, _mm256_sign_epi32(d1, w));
			if constexpr (!magnitude) {
				const __m256i sign = _mm256_set1_epi32(int(0x80000000u));
				v0 = _mm256_xor_si256(_mm256_sign_epi32(v0, z0), _mm256_and_si256(sign, _mm256_slli_epi32(x, 16)));
				v1 = _mm256_xor_si256(_mm256_sign_epi32(v1, z1), _mm256_and_si256(sign, x));
			}
			return { { _mm256_castsi256_ps(v0), _mm256_castsi256_ps(v1) } };
		}
		/// the encodings in the lowest bits of sums with addends
		POSIT_AVX2_INLINE static __m256i write(const V (&t)[parts]) noexcept { return _mm256_blend_epi16(_mm256_castps_si256(t[0]), _mm256_slli_epi32(_mm256_castps_si256(t[1]), 16), 0xAA); }
		POSIT_AVX2_INLINE static __m256i size_of(__m256i x) noexcept { return _mm256_abs_epi16(x); }
		POSIT_AVX2_INLINE static __m256i sign(__m256i r, __m256i x) noexcept { return _mm256_sign_epi16(r, x); }
		POSIT_AVX2_INLINE static __m256i is_zero(__m256i x) noexcept { return _mm256_cmpeq_epi16(x, _mm256_setzero_si256()); }
		POSIT_AVX2_INLINE static __m256i ones() noexcept { return _mm256_set1_epi16(1); }
		/// whether a lane is negative, and r with NaR in these lanes
		POSIT_AVX2_INLINE static bool any_negative(__m256i m) noexcept { return (unsigned(_mm256_movemask_epi8(m)) & 0xAAAAAAAAu) != 0u; }
		POSIT_AVX2_INLINE static __m256i nar_where_negative(__m256i r, __m256i m) noexcept {
			const __m256i bad = _mm256_srai_epi16(m, 15);
			return _mm256_or_si256(_mm256_andnot_si256(bad, r), _mm256_slli_epi16(bad, 15));
		}
	};

	// 32 bits: elements 0 1 4 5 and 2 3 6 7 in doubles
	template<unsigned es>
	struct block<32u, es> {
		using L = double_lanes;
		using V = __m256d;
		static constexpr std::size_t size = 8, parts = 2;
		V v[parts];
		template<bool magnitude>
		POSIT_AVX2_INLINE static block read(__m256i x, __m256i m) noexcept {
			if constexpr (magnitude) m = _mm256_max_epu32(m, _mm256_set1_epi32(1));
			const __m256i y    = _mm256_add_epi32(m, m);                                // the regime on top
			const __m256i same = _mm256_srai_epi32(y, 31);                              // -1 for a regime of ones
			__m256i z          = _mm256_xor_si256(y, same);
			z = _mm256_andnot_si256(_mm256_srli_epi32(z, 1), z);                        // the leading bit alone near the top: no rounding up
			const __m256i top  = _mm256_srli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(z)), 23);
			const __m256i rest = _mm256_sllv_epi32(y, _mm256_sub_epi32(_mm256_set1_epi32(159), top));   // exponent and fraction
			const __m256i k    = _mm256_xor_si256(_mm256_sub_epi32(top, _mm256_set1_epi32(158)), same);
			__m256i high = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(k, 20 + int(es)), _mm256_srli_epi32(rest, 12 - int(es))), _mm256_set1_epi32(1023 << 20));
			if constexpr (!magnitude) high = _mm256_or_si256(_mm256_sign_epi32(high, m), _mm256_and_si256(x, _mm256_set1_epi32(int(0x80000000u))));
			const __m256i low = _mm256_slli_epi32(rest, 20 + int(es));
			return { { _mm256_castsi256_pd(_mm256_unpacklo_epi32(low, high)), _mm256_castsi256_pd(_mm256_unpackhi_epi32(low, high)) } };
		}
		POSIT_AVX2_INLINE static __m256i write(const V (&t)[parts]) noexcept { return _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castpd_ps(t[0]), _mm256_castpd_ps(t[1]), 0x88)); }
		POSIT_AVX2_INLINE static __m256i size_of(__m256i x) noexcept { return _mm256_abs_epi32(x); }
		POSIT_AVX2_INLINE static __m256i sign(__m256i r, __m256i x) noexcept { return _mm256_sign_epi32(r, x); }
		POSIT_AVX2_INLINE static __m256i is_zero(__m256i x) noexcept { return _mm256_cmpeq_epi32(x, _mm256_setzero_si256()); }
		POSIT_AVX2_INLINE static __m256i ones() noexcept { return _mm256_set1_epi32(1); }
		POSIT_AVX2_INLINE static bool any_negative(__m256i m) noexcept { return _mm256_movemask_ps(_mm256_castsi256_ps(m)) != 0; }
		POSIT_AVX2_INLINE static __m256i nar_where_negative(__m256i r, __m256i m) noexcept {
			const __m256i bad = _mm256_srai_epi32(m, 31);
			return _mm256_or_si256(_mm256_andnot_si256(bad, r), _mm256_slli_epi32(bad, 31));
		}
	};

#endif // POSIT_BATCH_AVX2

}}} // namespace sw::universal::posit_batch
