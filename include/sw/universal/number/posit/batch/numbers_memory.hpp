#pragma once
// numbers_memory.hpp: arrays of posits as native numbers, 16 floats or 8 doubles at a time, and back
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// To read: the encoding of a posit below 1 has zeros up to the end of its regime. As an integer that is converted to a float, it
// has the length of the regime in the exponent, and its other bits follow in the order they have in the float of the
// value: a shift and a constant make that one. Above 1 the same holds for what is left to the largest encoding,
// with the opposite logarithm.
//
// To write: a number that depends on the sign and the exponent is added, so large that the last bit of the sum
// is worth one step from posit to posit. The addition rounds as a posit does, and the lowest bits of the sum are the
// encoding (see posit_native.hpp).
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <universal/number/posit/posit.hpp>
#include <universal/number/posit/batch/numbers.hpp>
#include <universal/number/posit/batch/vector_codec.hpp>

namespace sw { namespace universal { namespace posit_approximate {

	/// The encoding of the posit next to a native number, NaR for infinities and NaN. Numbers that are so small that they have lost
	/// precision count as zero
	template<unsigned nbits, unsigned es, typename Real>
	POSIT_NATIVE_INLINE posit_native::code encoding_next_to(Real x) noexcept {
		const Real size = std::fabs(x);
		if (size < std::numeric_limits<Real>::min()) return 0u;
		if constexpr (std::is_same_v<Real, double>) {                                // the table for doubles ends at 2^970
			if (0x1p960 < size && size <= std::numeric_limits<double>::max()) x = std::copysign(0x1p960, x);
		}
		return posit_native::encode<nbits, es>(double(x));
	}

	/// a native number to memory
	template<typename Real, typename T>
	inline void store_one(T* p, Real x) noexcept { *p = T(x); }
	template<typename Real, unsigned nbits, unsigned es, typename bt>
	inline void store_one(posit<nbits, es, bt>* p, Real x) {
		if constexpr (posit_native::supported<nbits, es>) p->setbits(encoding_next_to<nbits, es>(x));
		else if (std::fabs(x) < std::numeric_limits<Real>::min()) p->setzero();
		else *p = posit<nbits, es, bt>(x);
	}
	template<typename Real, typename T>
	inline void store_one(const T*, Real) noexcept {}

#if POSIT_BATCH_AVX2

	/// posit_native::rounding for floats: what to add, by the nine leading bits. A NaN that holds the encoding stands
	/// where no float is large enough, and for infinities and NaN
	template<unsigned nbits, unsigned es>
	struct float_rounding_table {
		alignas(64) float addend[512];
		constexpr float_rounding_table() noexcept : addend{} {
			for (int i = 0; i < 512; ++i) {
				const int exponent = i & 255, sign = i >> 8;
				// the addend for doubles has 29 more bits below the sum
				const std::uint64_t wide = std::bit_cast<std::uint64_t>(posit_native::rounding<nbits, es>.addend[2048 * sign + exponent - 127 + 1023]);
				int scale         = int(wide >> 52) - 1023 - 29;
				std::int32_t code = std::int32_t(std::int64_t(wide << 12 >> 12) - (std::int64_t(1) << 51));
				if (exponent == 0) { scale = -100; code = 0; }
				if (exponent == 255) code = std::int32_t(posit_word::nar<nbits>);
				const bool none = exponent == 255 || scale > 127;
				addend[i] = std::bit_cast<float>(none ? 0x7FC00000u + (std::uint32_t(code) & std::uint32_t(posit_word::mask<nbits>)) : (std::uint32_t(scale + 127) << 23) + (1u << 22) + std::uint32_t(code));
			}
		}
	};
	template<unsigned nbits, unsigned es> inline constexpr float_rounding_table<nbits, es> float_rounding{};

	// A gather waits for the old value of the register it writes to, so it gets a new one. The compiler leaves
	// that out if it knows that the mask is complete
	POSIT_AVX2_INLINE __m256i complete_mask() noexcept { __m256i m = _mm256_set1_epi32(-1); __asm__("" : "+x"(m)); return m; }

	// the encodings of floats in the lowest bits of the lanes. The other bits have no meaning
	template<unsigned nbits, unsigned es>
	POSIT_AVX2_INLINE __m256i encodings_of(__m256 s) noexcept {
		s = _mm256_max_ps(s, _mm256_set1_ps(-std::numeric_limits<float>::infinity()));     // the second one for a NaN: the sum keeps that of the table
		const __m256i index = _mm256_srli_epi32(_mm256_castps_si256(s), 23);
		const float* const table = float_rounding<nbits, es>.addend;
		const __m256 addend = _mm256_mask_i32gather_ps(_mm256_setzero_ps(), table, index, _mm256_castsi256_ps(complete_mask()), 4);
		return _mm256_castps_si256(_mm256_add_ps(s, addend));
	}
	template<unsigned nbits, unsigned es>
	POSIT_AVX2_INLINE __m256i encodings_of(__m256d s0, __m256d s1) noexcept {
		const double* const table = posit_native::rounding<nbits, es>.addend;
		const __m256d a0 = _mm256_mask_i64gather_pd(_mm256_setzero_pd(), table, _mm256_srli_epi64(_mm256_castpd_si256(s0), 52), _mm256_castsi256_pd(complete_mask()), 8);
		const __m256d a1 = _mm256_mask_i64gather_pd(_mm256_setzero_pd(), table, _mm256_srli_epi64(_mm256_castpd_si256(s1), 52), _mm256_castsi256_pd(complete_mask()), 8);
		const __m256d t0 = _mm256_add_pd(s0, a0), t1 = _mm256_add_pd(s1, a1);
		if (_mm256_movemask_pd(_mm256_cmp_pd(t0, t1, _CMP_UNORD_Q)) != 0) [[unlikely]] {   // infinite, NaN, or beyond the table
			alignas(32) double value[8];
			alignas(32) posit_native::code code[8];
			_mm256_store_pd(value, s0); _mm256_store_pd(value + 4, s1);
			for (int i = 0; i < 8; ++i) code[i] = encoding_next_to<nbits, es>(value[i]);
			return _mm256_load_si256(reinterpret_cast<const __m256i*>(code));
		}
		const __m256 lower = _mm256_shuffle_ps(_mm256_castpd_ps(t0), _mm256_castpd_ps(t1), 0x88);
		return _mm256_permute4x64_epi64(_mm256_castps_si256(lower), 0xD8);
	}

	// eight encodings in the highest bits of 32-bit lanes, with zeros behind them: those of 32 bits with the same value
	template<unsigned nbits>
	POSIT_AVX2_INLINE __m256i encodings_at(const void* p) noexcept {
		if constexpr (nbits == 32u) return _mm256_loadu_si256(static_cast<const __m256i*>(p));
		else return _mm256_slli_epi32(posit_batch::load_encodings<nbits>(p), 32 - int(nbits));
	}

	// the values of eight encodings with at most 16 bits that are not zero
	template<unsigned es>
	POSIT_AVX2_INLINE __m256 floats_of(__m256i x) noexcept {
		const __m256i sign = _mm256_set1_epi32(int(0x80000000u)), one = _mm256_set1_epi32(0x40000000);
		const __m256i w = _mm256_sub_epi32(_mm256_abs_epi32(x), one);
		const __m256i z = _mm256_sub_epi32(one, _mm256_abs_epi32(w));               // from 0 up to 1, and from there down again
		const __m256i bits = _mm256_slli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(z)), int(es));
		const __m256i log  = _mm256_sub_epi32(_mm256_set1_epi32(int(std::uint32_t(127 + 30) << (23u + es))), bits);
		const __m256i size = _mm256_add_epi32(_mm256_set1_epi32(127 << 23), _mm256_sign_epi32(log, w));
		// z is 0 for zero and for NaR, whose NaN has all bits
		const __m256i value = _mm256_or_si256(_mm256_sign_epi32(size, z), _mm256_and_si256(x, sign));
		return _mm256_castsi256_ps(_mm256_or_si256(value, _mm256_cmpeq_epi32(x, sign)));
	}
	// the values of eight encodings of 32 bits, whose integers are no floats: the regime has to be cut off first
	template<unsigned es>
	POSIT_AVX2_INLINE void doubles_of(__m256i x, __m256d& r0, __m256d& r1) noexcept {
		const __m256i sign = _mm256_set1_epi32(int(0x80000000u));
		x = _mm256_permute4x64_epi64(x, 0xD8);                                      // unpacking leaves the halves apart
		const __m256i m    = _mm256_abs_epi32(x);
		const __m256i y    = _mm256_add_epi32(m, m);                                // the regime on top
		const __m256i ones = _mm256_srai_epi32(y, 31);
		__m256i z          = _mm256_xor_si256(y, ones);
		z = _mm256_andnot_si256(_mm256_srli_epi32(z, 1), z);                        // the leading bit alone near the top: no rounding up
		const __m256i top  = _mm256_srli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(z)), 23);
		const __m256i rest = _mm256_sllv_epi32(y, _mm256_sub_epi32(_mm256_set1_epi32(159), top));   // exponent and fraction
		const __m256i k    = _mm256_xor_si256(_mm256_sub_epi32(top, _mm256_set1_epi32(158)), ones);
		const __m256i size = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(k, 20 + int(es)), _mm256_srli_epi32(rest, 12 - int(es))), _mm256_set1_epi32(1023 << 20));
		const __m256i high = _mm256_or_si256(_mm256_or_si256(_mm256_sign_epi32(size, m), _mm256_and_si256(x, sign)), _mm256_cmpeq_epi32(x, sign));
		const __m256i low  = _mm256_slli_epi32(rest, 20 + int(es));
		r0 = _mm256_castsi256_pd(_mm256_unpacklo_epi32(low, high));
		r1 = _mm256_castsi256_pd(_mm256_unpackhi_epi32(low, high));
	}

	/// the elements from p on
	template<typename T>
	POSIT_AVX2_INLINE void load(numbers<vector_lanes<float>>& x, const T* p) noexcept {
		if constexpr (std::is_same_v<T, float>) { x.part[0] = _mm256_loadu_ps(p); x.part[1] = _mm256_loadu_ps(p + 8); }
		else { x.part[0] = floats_of<T::es>(encodings_at<T::nbits>(p)); x.part[1] = floats_of<T::es>(encodings_at<T::nbits>(p + 8)); }
	}
	template<typename T>
	POSIT_AVX2_INLINE void load(numbers<vector_lanes<double>>& x, const T* p) noexcept {
		const auto widen = [&](__m256 f) POSIT_AVX2_STEP { x.part[0] = _mm256_cvtps_pd(_mm256_castps256_ps128(f)); x.part[1] = _mm256_cvtps_pd(_mm256_extractf128_ps(f, 1)); };
		if constexpr (std::is_same_v<T, double>) { x.part[0] = _mm256_loadu_pd(p); x.part[1] = _mm256_loadu_pd(p + 4); }
		else if constexpr (std::is_same_v<T, float>) widen(_mm256_loadu_ps(p));
		else if constexpr (T::nbits <= 16u) widen(floats_of<T::es>(encodings_at<T::nbits>(p)));
		else {
			__m256d lo, hi;
			doubles_of<T::es>(encodings_at<T::nbits>(p), lo, hi);
			x.part[0] = lo; x.part[1] = hi;
		}
	}

	// eight encodings from the lowest bits of the lanes to memory
	template<unsigned nbits>
	POSIT_AVX2_INLINE void store_encodings(void* p, __m256i r) noexcept {
		if constexpr (nbits == 32u) _mm256_storeu_si256(static_cast<__m256i*>(p), r);
		else {
			r = _mm256_and_si256(r, _mm256_set1_epi32(int(posit_word::mask<nbits>)));
			const __m128i half = _mm_packus_epi32(_mm256_castsi256_si128(r), _mm256_extracti128_si256(r, 1));
			if constexpr (nbits == 16u) _mm_storeu_si128(static_cast<__m128i*>(p), half);
			else _mm_storel_epi64(static_cast<__m128i*>(p), _mm_packus_epi16(half, half));
		}
	}

	/// the numbers, rounded once, as the elements from p on
	template<typename T>
	POSIT_AVX2_INLINE void store(T* p, const numbers<vector_lanes<float>>& x) noexcept {
		if constexpr (std::is_same_v<T, float>) { _mm256_storeu_ps(p, x.part[0]); _mm256_storeu_ps(p + 8, x.part[1]); }
		else {
			const __m256i low = _mm256_set1_epi32(int(posit_word::mask<T::nbits>));
			const __m256i r0 = _mm256_and_si256(encodings_of<T::nbits, T::es>(x.part[0]), low), r1 = _mm256_and_si256(encodings_of<T::nbits, T::es>(x.part[1]), low);
			const __m256i r = _mm256_permute4x64_epi64(_mm256_packus_epi32(r0, r1), 0xD8);
			if constexpr (T::nbits == 16u) _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), r);
			else _mm_storeu_si128(reinterpret_cast<__m128i*>(p), _mm_packus_epi16(_mm256_castsi256_si128(r), _mm256_extracti128_si256(r, 1)));
		}
	}
	template<typename T>
	POSIT_AVX2_INLINE void store(T* p, const numbers<vector_lanes<double>>& x) noexcept {
		if constexpr (std::is_same_v<T, double>) { _mm256_storeu_pd(p, x.part[0]); _mm256_storeu_pd(p + 4, x.part[1]); }
		else if constexpr (std::is_same_v<T, float>) { _mm_storeu_ps(p, _mm256_cvtpd_ps(x.part[0])); _mm_storeu_ps(p + 4, _mm256_cvtpd_ps(x.part[1])); }
		else store_encodings<T::nbits>(p, encodings_of<T::nbits, T::es>(x.part[0], x.part[1]));
	}
	// arrays that are only read
	template<typename T> POSIT_AVX2_INLINE void store(const T*, const numbers<vector_lanes<float>>&) noexcept {}
	template<typename T> POSIT_AVX2_INLINE void store(const T*, const numbers<vector_lanes<double>>&) noexcept {}

#endif // POSIT_BATCH_AVX2

}}} // namespace sw::universal::posit_approximate
