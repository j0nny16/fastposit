#pragma once
// blocks.hpp: a whole register of encodings at once as native lanes, and back by one addition
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// For operations that treat all elements alike the order of the elements does not matter. So a block takes the
// order that costs least to read and to write: the 16-bit encodings of even index in one vector and those of
// odd index in the other, for example. NaR is not looked for: a block gives it some value, and who uses the
// block finds it by the magnitude of its encoding, the only one that is negative.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <universal/number/posit/posit_native.hpp>
#include <universal/number/posit/batch/vector_codec.hpp>

namespace sw { namespace universal { namespace posit_batch {

#if POSIT_BATCH_AVX2

	///////////////////////////////////////////////////////////////////
	///   rounding

	/// the addends for results of posit arithmetic: a sum, product, quotient or root is 0 or a normal number
	template<unsigned nbits, unsigned es>
	POSIT_AVX2_INLINE __m256 addend_of(__m256 s) noexcept { return look_up(addends<nbits, es, float, false>.addend, _mm256_srli_epi32(_mm256_castps_si256(s), 23)); }
	template<unsigned nbits, unsigned es>
	POSIT_AVX2_INLINE __m256d addend_of(__m256d s) noexcept { return look_up(addends<nbits, es, double, false>.addend, _mm256_srli_epi64(_mm256_castpd_si256(s), 52)); }

	// Rounding to odd: s, whose exact value is s + rest, or its neighbor on the side of rest, whichever is odd.
	// No posit and no tie between two posits is odd, so rounding that to a posit rounds the exact value. Here for s > 0;
	// the lowest three bits of the result are not those of the odd number, but not zero either
	POSIT_AVX2_INLINE __m256 to_odd(__m256 s, __m256 rest) noexcept {
		const __m256i r = _mm256_castps_si256(rest);
		return _mm256_castsi256_ps(_mm256_or_si256(_mm256_add_epi32(_mm256_castps_si256(s), _mm256_srai_epi32(r, 31)), _mm256_min_epu32(r, _mm256_set1_epi32(1))));
	}
	POSIT_AVX2_INLINE __m256d to_odd(__m256d s, __m256d rest) noexcept {
		// the sign of rest, and bits of its exponent, which has one of them set for every rest from 2^-511 on
		const __m256i r = _mm256_castpd_si256(rest);
		return _mm256_castsi256_pd(_mm256_or_si256(_mm256_sub_epi64(_mm256_castpd_si256(s), _mm256_srli_epi64(r, 63)), _mm256_srli_epi64(r, 61)));
	}
	// to_odd takes a rest that is positive where the magnitude of s is too small: this one turns it around where s, or
	// another number of its sign, is negative
	POSIT_AVX2_INLINE __m256 toward(__m256 rest, __m256 s) noexcept { return _mm256_castsi256_ps(_mm256_sign_epi32(_mm256_castps_si256(rest), _mm256_castps_si256(s))); }
	POSIT_AVX2_INLINE __m256d toward(__m256d rest, __m256d s) noexcept { return _mm256_castsi256_pd(_mm256_sign_epi32(_mm256_castpd_si256(rest), _mm256_castpd_si256(s))); }

	///////////////////////////////////////////////////////////////////
	///   blocks

	/// What a block holds:
	///   value      the values, and some number for NaR
	///   or_nan     the values, and NaN for NaR
	///   positive   the magnitudes, and some number for zero, too. The sign of the encoding, which the result needs anyway,
	///              makes a zero of it again
	enum class reading { value, or_nan, positive };

	template<unsigned es>
	POSIT_AVX2_INLINE __m256i times_two_to_es(__m256i bits) noexcept {
		if constexpr (es == 0u) return bits;
		else if constexpr (es == 1u) return _mm256_add_epi32(bits, bits);
		else return _mm256_slli_epi32(bits, int(es));
	}

	// sixteen encodings of 16 bits as floats, by the conversion described at decode_ps: those of even index, those of odd index
	struct two_floats { __m256 even, odd; };
	template<unsigned es, reading how>
	POSIT_AVX2_INLINE two_floats read_floats(__m256i x) noexcept {
		const __m256i half = _mm256_set1_epi16(1 << 14), upper = _mm256_set1_epi32(int(0xFFFF0000u));
		const __m256i m = _mm256_abs_epi16(x), w = _mm256_sub_epi16(m, half);
		__m256i z = _mm256_sub_epi16(half, _mm256_abs_epi16(w));
		// For es = 2 zero would read as 2^-116. A quotient of that has a subnormal remainder, which costs more than a hundred
		// cycles. So it reads as minpos
		if constexpr (how == reading::positive && es == 2u) z = _mm256_max_epi16(z, _mm256_set1_epi16(1));
		const __m256i z0 = _mm256_slli_epi32(z, 16), z1 = _mm256_and_si256(z, upper);
		const __m256i top = _mm256_set1_epi32(int(top_of_floats<es>));
		const __m256i d0 = _mm256_sub_epi32(top, times_two_to_es<es>(_mm256_castps_si256(_mm256_cvtepi32_ps(z0))));
		const __m256i d1 = _mm256_sub_epi32(top, times_two_to_es<es>(_mm256_castps_si256(_mm256_cvtepi32_ps(z1))));
		const __m256i e0 = _mm256_sign_epi32(d0, _mm256_slli_epi32(w, 16)), e1 = _mm256_sign_epi32(d1, w);
		if constexpr (how == reading::positive) {
			const __m256i one = _mm256_set1_epi32(127 << 23);
			return { _mm256_castsi256_ps(_mm256_add_epi32(one, e0)), _mm256_castsi256_ps(_mm256_add_epi32(one, e1)) };
		}
		else {
			// 1.0 with the signs, and 0 for zero
			const __m256i one = _mm256_or_si256(_mm256_and_si256(x, _mm256_set1_epi16(std::int16_t(-0x8000))), _mm256_set1_epi16(127 << 7));
			__m256i r0 = _mm256_sign_epi32(_mm256_add_epi32(_mm256_slli_epi32(one, 16), e0), z0);
			__m256i r1 = _mm256_sign_epi32(_mm256_add_epi32(_mm256_and_si256(one, upper), e1), z1);
			if constexpr (how == reading::or_nan) {
				if ((unsigned(_mm256_movemask_epi8(m)) & 0xAAAAAAAAu) != 0u) [[unlikely]] {      // only the magnitude of NaR is negative
					const __m256i nar = _mm256_srai_epi16(m, 15);
					r0 = _mm256_or_si256(r0, _mm256_slli_epi32(nar, 16)); r1 = _mm256_or_si256(r1, _mm256_and_si256(nar, upper));
				}
			}
			return { _mm256_castsi256_ps(r0), _mm256_castsi256_ps(r1) };
		}
	}

	/// a register of encodings in native lanes
	template<unsigned nbits, unsigned es, bool floats = float_lanes<nbits, es>>
	struct block;

	// what blocks of 16 bits have in common
	struct words_of_16_bits {
		POSIT_AVX2_INLINE static __m256i size(__m256i x) noexcept { return _mm256_abs_epi16(x); }
		POSIT_AVX2_INLINE static __m256i sign(__m256i r, __m256i x) noexcept { return _mm256_sign_epi16(r, x); }      // r, -r or 0
		POSIT_AVX2_INLINE static __m256i zeros(__m256i x) noexcept { return _mm256_cmpeq_epi16(x, _mm256_setzero_si256()); }
		// whether a lane is negative, and r, with NaR where one is
		POSIT_AVX2_INLINE static bool any(__m256i bad) noexcept { return (unsigned(_mm256_movemask_epi8(bad)) & 0xAAAAAAAAu) != 0u; }
		POSIT_AVX2_INLINE static __m256i nar_if(__m256i r, __m256i bad) noexcept {
			if (any(bad)) [[unlikely]] {
				const __m256i all = _mm256_srai_epi16(bad, 15);
				r = _mm256_or_si256(_mm256_andnot_si256(all, r), _mm256_slli_epi16(all, 15));
			}
			return r;
		}
	};

	template<unsigned es>
	struct block<16u, es, true> : words_of_16_bits {
		using L = single_lanes;
		using V = __m256;
		static constexpr std::size_t parts = 2;
		V v[parts];
		POSIT_AVX2_INLINE static V addend(V s) noexcept { return addend_of<16u, es>(s); }
		template<reading how>
		POSIT_AVX2_INLINE static block read(__m256i x) noexcept {
			const two_floats f = read_floats<es, how>(x);
			return { {}, { f.even, f.odd } };
		}
		/// the encodings from sums with addends
		POSIT_AVX2_INLINE static __m256i write(const V (&t)[parts]) noexcept {
			return _mm256_blend_epi16(_mm256_castps_si256(t[0]), _mm256_slli_epi32(_mm256_castps_si256(t[1]), 16), 0xAA);
		}
	};

	// products of posit<16, 3> are no floats
	template<unsigned es>
	struct block<16u, es, false> : words_of_16_bits {
		using L = double_lanes;
		using V = __m256d;
		static constexpr std::size_t parts = 4;
		V v[parts];
		POSIT_AVX2_INLINE static V addend(V s) noexcept { return addend_of<16u, es>(s); }
		template<reading how>
		POSIT_AVX2_INLINE static block read(__m256i x) noexcept {
			const two_floats f = read_floats<es, how>(x);
			return { {}, { _mm256_cvtps_pd(_mm256_castps256_ps128(f.even)), _mm256_cvtps_pd(_mm256_extractf128_ps(f.even, 1)),
			               _mm256_cvtps_pd(_mm256_castps256_ps128(f.odd)),  _mm256_cvtps_pd(_mm256_extractf128_ps(f.odd, 1)) } };
		}
		POSIT_AVX2_INLINE static __m256i write(const V (&t)[parts]) noexcept {
			const __m256i even = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castpd_ps(t[0]), _mm256_castpd_ps(t[1]), 0x88));
			const __m256i odd  = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castpd_ps(t[2]), _mm256_castpd_ps(t[3]), 0x88));
			return _mm256_permute4x64_epi64(_mm256_blend_epi16(even, _mm256_slli_epi32(odd, 16), 0xAA), 0xD8);
		}
	};

	// 32 bits: elements 0 1 4 5 and 2 3 6 7
	template<unsigned es>
	struct block<32u, es, false> {
		using L = double_lanes;
		using V = __m256d;
		static constexpr std::size_t parts = 2;
		V v[parts];
		POSIT_AVX2_INLINE static V addend(V s) noexcept { return addend_of<32u, es>(s); }
		template<reading how>
		POSIT_AVX2_INLINE static block read(__m256i x) noexcept {
			const __m256i m = size(x);
			double_halves d = read_words<es, how != reading::positive>(m);
			if constexpr (how != reading::positive) d.upper = _mm256_or_si256(d.upper, _mm256_and_si256(x, _mm256_set1_epi32(int(0x80000000u))));
			if constexpr (how == reading::or_nan) {
				if (_mm256_movemask_ps(_mm256_castsi256_ps(m)) != 0) [[unlikely]] d.upper = _mm256_or_si256(d.upper, _mm256_srai_epi32(m, 31));
			}
			return { { _mm256_castsi256_pd(_mm256_unpacklo_epi32(d.lower, d.upper)), _mm256_castsi256_pd(_mm256_unpackhi_epi32(d.lower, d.upper)) } };
		}
		POSIT_AVX2_INLINE static __m256i write(const V (&t)[parts]) noexcept {
			return _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castpd_ps(t[0]), _mm256_castpd_ps(t[1]), 0x88));
		}
		POSIT_AVX2_INLINE static __m256i size(__m256i x) noexcept { return _mm256_abs_epi32(x); }
		POSIT_AVX2_INLINE static __m256i sign(__m256i r, __m256i x) noexcept { return _mm256_sign_epi32(r, x); }
		POSIT_AVX2_INLINE static __m256i zeros(__m256i x) noexcept { return _mm256_cmpeq_epi32(x, _mm256_setzero_si256()); }
		POSIT_AVX2_INLINE static bool any(__m256i bad) noexcept { return _mm256_movemask_ps(_mm256_castsi256_ps(bad)) != 0; }
		POSIT_AVX2_INLINE static __m256i nar_if(__m256i r, __m256i bad) noexcept {
			if (any(bad)) [[unlikely]] {
				const __m256i all = _mm256_srai_epi32(bad, 31);
				r = _mm256_or_si256(_mm256_andnot_si256(all, r), _mm256_slli_epi32(all, 31));
			}
			return r;
		}
	};

	// The lowest bytes of 32-bit lanes, which are bytes 0, 1, 2 and 3 of the lanes of the result
	POSIT_AVX2_INLINE __m256i join_bytes(__m256i b0, __m256i b1, __m256i b2, __m256i b3) noexcept {
		const __m256i even = _mm256_blend_epi16(b0, _mm256_slli_epi32(b2, 16), 0xAA), odd = _mm256_blend_epi16(b1, _mm256_slli_epi32(b3, 16), 0xAA);
		return _mm256_or_si256(_mm256_and_si256(even, _mm256_set1_epi16(255)), _mm256_slli_epi16(odd, 8));
	}

	// 8 bits: bytes 0, 1, 2 and 3 of every 32 bits
	template<unsigned es>
	struct block<8u, es, true> {
		using L = single_lanes;
		using V = __m256;
		static constexpr std::size_t parts = 4;
		V v[parts];
		POSIT_AVX2_INLINE static V addend(V s) noexcept { return addend_of<8u, es>(s); }
		template<reading how>
		POSIT_AVX2_INLINE static block read(__m256i x) noexcept {
			if constexpr (how == reading::positive) x = _mm256_max_epu8(size(x), _mm256_set1_epi8(1));
			const float* const table = float_table<es>.value;                           // from the most negative encoding on
			const __m256i i = _mm256_xor_si256(x, _mm256_set1_epi8(-128)), low = _mm256_set1_epi32(255);
			return { { look_up(table, _mm256_and_si256(i, low)), look_up(table, _mm256_and_si256(_mm256_srli_epi32(i, 8), low)),
			           look_up(table, _mm256_and_si256(_mm256_srli_epi32(i, 16), low)), look_up(table, _mm256_srli_epi32(i, 24)) } };
		}
		POSIT_AVX2_INLINE static __m256i write(const V (&t)[parts]) noexcept {
			return join_bytes(_mm256_castps_si256(t[0]), _mm256_castps_si256(t[1]), _mm256_castps_si256(t[2]), _mm256_castps_si256(t[3]));
		}
		POSIT_AVX2_INLINE static __m256i size(__m256i x) noexcept { return _mm256_abs_epi8(x); }
		POSIT_AVX2_INLINE static __m256i sign(__m256i r, __m256i x) noexcept { return _mm256_sign_epi8(r, x); }
		POSIT_AVX2_INLINE static __m256i zeros(__m256i x) noexcept { return _mm256_cmpeq_epi8(x, _mm256_setzero_si256()); }
		POSIT_AVX2_INLINE static bool any(__m256i bad) noexcept { return _mm256_movemask_epi8(bad) != 0; }
		POSIT_AVX2_INLINE static __m256i nar_if(__m256i r, __m256i bad) noexcept {
			if (any(bad)) [[unlikely]] {
				const __m256i all = _mm256_cmpgt_epi8(_mm256_setzero_si256(), bad);
				r = _mm256_or_si256(_mm256_andnot_si256(all, r), _mm256_and_si256(all, _mm256_set1_epi8(-128)));
			}
			return r;
		}
	};

	///////////////////////////////////////////////////////////////////
	///   memory

	POSIT_AVX2_INLINE __m256i load_register(const void* p) noexcept { return _mm256_loadu_si256(static_cast<const __m256i*>(p)); }
	POSIT_AVX2_INLINE void store_register(void* p, __m256i x) noexcept { _mm256_storeu_si256(static_cast<__m256i*>(p), x); }

	/// Fewer than 32 bytes: the first and the last 16, 8, 4 or 2 of them, which may overlap, over and over
	POSIT_AVX2_INLINE __m256i load_few(const void* p, std::size_t bytes) noexcept {
		const unsigned char* const first = static_cast<const unsigned char*>(p);
		if (bytes >= 16u) {
			const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(first)), b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(first + bytes - 16u));
			return _mm256_inserti128_si256(_mm256_castsi128_si256(a), b, 1);
		}
		if (bytes >= 8u) {
			const __m128i a = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(first)), b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(first + bytes - 8u));
			return _mm256_broadcastsi128_si256(_mm_unpacklo_epi64(a, b));
		}
		if (bytes >= 4u) {
			std::uint32_t a, b;
			std::memcpy(&a, first, 4u); std::memcpy(&b, first + bytes - 4u, 4u);
			return _mm256_set1_epi64x(std::int64_t((std::uint64_t(b) << 32) | a));
		}
		if (bytes >= 2u) {
			std::uint16_t a, b;
			std::memcpy(&a, first, 2u); std::memcpy(&b, first + bytes - 2u, 2u);
			return _mm256_set1_epi32(int((std::uint32_t(b) << 16) | a));
		}
		return _mm256_set1_epi8(static_cast<char>(*first));
	}
	/// the other way round: a result for elements that load_few has read
	POSIT_AVX2_INLINE void store_few(void* p, std::size_t bytes, __m256i x) noexcept {
		unsigned char* const first = static_cast<unsigned char*>(p);
		const __m128i low = _mm256_castsi256_si128(x);
		if (bytes >= 16u) {
			_mm_storeu_si128(reinterpret_cast<__m128i*>(first), low);
			_mm_storeu_si128(reinterpret_cast<__m128i*>(first + bytes - 16u), _mm256_extracti128_si256(x, 1));
			return;
		}
		const std::uint64_t a = std::uint64_t(_mm_cvtsi128_si64(low));
		if (bytes >= 8u) {
			const std::uint64_t b = std::uint64_t(_mm_extract_epi64(low, 1));
			std::memcpy(first, &a, 8u); std::memcpy(first + bytes - 8u, &b, 8u);
		}
		else if (bytes >= 4u) {
			const std::uint32_t b = std::uint32_t(a >> 32);
			std::memcpy(first, &a, 4u); std::memcpy(first + bytes - 4u, &b, 4u);
		}
		else if (bytes >= 2u) {
			const std::uint16_t b = std::uint16_t(a >> 16);
			std::memcpy(first, &a, 2u); std::memcpy(first + bytes - 2u, &b, 2u);
		}
		else *first = static_cast<unsigned char>(a);
	}

#endif // POSIT_BATCH_AVX2

}}} // namespace sw::universal::posit_batch
