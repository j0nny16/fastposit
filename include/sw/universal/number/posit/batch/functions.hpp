#pragma once
// functions.hpp: a mathematical function of every element of a posit array
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// The kernels are those of the functions of one posit, for four doubles at once, and so is the test whether they decide
// the result (math/native_functions.hpp). Elements that they leave open go to the function of one posit, which gives all
// results in every case: with other processors, for other configurations, and for a few elements. Up to 10 bits that is a
// table, and faster than vectors.
//
// The arrays may be the same, but must not overlap otherwise.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <universal/number/posit/batch/elementwise.hpp>
#include <universal/number/posit/math/native_functions.hpp>
#include <universal/number/posit/mathlib.hpp>

#if POSIT_BATCH_AVX2
namespace sw { namespace universal { namespace posit_functions {

	struct four_doubles {
		using V = __m256d;
		static constexpr int  steps  = 1;
		static constexpr bool tables = false;

		POSIT_AVX2_INLINE static __m256i bits(V x) noexcept { return _mm256_castpd_si256(x); }
		POSIT_AVX2_INLINE static V number(__m256i b) noexcept { return _mm256_castsi256_pd(b); }
		POSIT_AVX2_INLINE static __m256i integers(word c) noexcept { return _mm256_set1_epi64x(static_cast<long long>(c)); }

		POSIT_AVX2_INLINE static V set(double c) noexcept { return _mm256_set1_pd(c); }
		POSIT_AVX2_INLINE static V fma(V a, V b, V c) noexcept { return _mm256_fmadd_pd(a, b, c); }
		POSIT_AVX2_INLINE static V fnma(V a, V b, V c) noexcept { return _mm256_fnmadd_pd(a, b, c); }
		POSIT_AVX2_INLINE static V sqrt(V a) noexcept { return _mm256_sqrt_pd(a); }
		POSIT_AVX2_INLINE static V abs(V a) noexcept { return _mm256_andnot_pd(_mm256_set1_pd(-0.0), a); }
		POSIT_AVX2_INLINE static V min(V a, V b) noexcept { return _mm256_min_pd(a, b); }
		POSIT_AVX2_INLINE static V max(V a, V b) noexcept { return _mm256_max_pd(a, b); }
		POSIT_AVX2_INLINE static V copysign(V a, V b) noexcept { return _mm256_or_pd(a, _mm256_and_pd(_mm256_set1_pd(-0.0), b)); }
		POSIT_AVX2_INLINE static V less(V a, V b) noexcept { return _mm256_cmp_pd(a, b, _CMP_LT_OQ); }
		POSIT_AVX2_INLINE static V select(V mask, V a, V b) noexcept { return _mm256_blendv_pd(b, a, mask); }
		POSIT_AVX2_INLINE static V keep(V mask, V a) noexcept { return _mm256_and_pd(mask, a); }
		POSIT_AVX2_INLINE static V drop(V mask, V a) noexcept { return _mm256_andnot_pd(mask, a); }
		POSIT_AVX2_INLINE static V if_less(V a, V b, V y) noexcept { return _mm256_or_pd(y, _mm256_cmp_pd(a, b, _CMP_NLT_UQ)); }   // ones are a NaN
		POSIT_AVX2_INLINE static V flip_odd(V x, V k) noexcept { return _mm256_xor_pd(x, number(_mm256_slli_epi64(bits(k), 63))); }
		POSIT_AVX2_INLINE static void swap_odd(V& a, V& b, V k) noexcept {
			const __m256i odd = _mm256_sub_epi64(_mm256_setzero_si256(), _mm256_and_si256(bits(k), integers(1u)));
			const V change = _mm256_and_pd(_mm256_xor_pd(a, b), number(odd));
			a = _mm256_xor_pd(a, change);
			b = _mm256_xor_pd(b, change);
		}
		POSIT_AVX2_INLINE static V power(V k) noexcept { return number(_mm256_add_epi64(_mm256_slli_epi64(bits(k), 52), integers(word(1023) << 52))); }
		POSIT_AVX2_INLINE static V split(V x, V& e, V& m) noexcept {
			const __m256i from = _mm256_sub_epi64(bits(x), integers(0x3FE6A09E667F3BCDull));      // sqrt(1/2)
			const __m256i exponent = _mm256_and_si256(from, integers(word(0xFFF) << 52));
			// an integer below 2^52 in the lowest bits of 2^52 is a number: AVX2 has no other way from 64-bit integers
			const __m256i raised = _mm256_srli_epi64(_mm256_add_epi64(from, integers(word(1024) << 52)), 52);
			e = _mm256_sub_pd(number(_mm256_or_si256(raised, integers(word(1023 + 52) << 52))), _mm256_set1_pd(0x1p52 + 1024.0));
			m = number(_mm256_sub_epi64(bits(x), exponent));
			return number(_mm256_sub_epi64(integers(word(1023) << 52), exponent));
		}
	};

#define POSIT_KERNEL POSIT_AVX2_INLINE static
#define POSIT_KERNEL_NAMESPACE vector
}}}
#include <universal/number/posit/math/kernels.hpp>
#undef POSIT_KERNEL
#undef POSIT_KERNEL_NAMESPACE
#endif // POSIT_BATCH_AVX2

namespace sw { namespace universal { namespace posit_batch {

#if POSIT_BATCH_AVX2
	namespace functions {
		using posit_functions::function;
		using posit_functions::precision;

		template<unsigned nbits, unsigned es, typename bt>
		inline constexpr bool vectors = vectorizable<nbits, es, bt> && posit_native::supported<nbits, es> && !posit_functions::tables<nbits>;

		// posit_functions::decided for four numbers: sums with the encodings in their lowest bits. The mask tells which hold
		template<int bits, unsigned nbits, unsigned es>
		POSIT_AVX2_INLINE __m256d decided(__m256d y, __m256d& sums) noexcept {
			__m256i all = _mm256_set1_epi32(-1);
			__asm__("" : "+x"(all));                      // see decode_ps
			const __m256d addend = _mm256_mask_i64gather_pd(_mm256_setzero_pd(), posit_native::rounding<nbits, es>.addend,
				_mm256_srli_epi64(_mm256_castpd_si256(y), 52), _mm256_castsi256_pd(all), 8);
			sums = _mm256_fmadd_pd(y, _mm256_set1_pd(1.0 + posit_functions::tolerance<bits>), addend);
			const __m256d below = _mm256_fmadd_pd(y, _mm256_set1_pd(1.0 - posit_functions::tolerance<bits>), addend);
			return _mm256_cmp_pd(sums, below, _CMP_EQ_OQ);
		}

		// r[i] = f(a[i]) for groups of eight, except where a bit of open[i / 8] is set
		template<function f, unsigned nbits, unsigned es, typename bt>
		POSIT_AVX2 inline void approximate(std::size_t groups, const posit<nbits, es, bt>* a, posit<nbits, es, bt>* r, std::uint8_t* open) noexcept {
			constexpr precision level = posit_functions::first<nbits>;
			using kernels = posit_functions::vector::kernels<posit_functions::four_doubles, level>;
			for (std::size_t g = 0; g < groups; ++g) {
				const eight_doubles x = decode_pd<nbits, es>(load_encodings<nbits>(a + 8u * g));
				__m256d lo, hi;
				const __m256d good_lo = decided<posit_functions::correct_bits<level>, nbits, es>(kernels::template of<f>(x.lo), lo);
				const __m256d good_hi = decided<posit_functions::correct_bits<level>, nbits, es>(kernels::template of<f>(x.hi), hi);
				const __m256 low_halves = _mm256_shuffle_ps(_mm256_castpd_ps(lo), _mm256_castpd_ps(hi), 0x88);
				store_encodings<nbits>(r + 8u * g, _mm256_permute4x64_epi64(_mm256_castps_si256(low_halves), 0xD8));
				open[g] = static_cast<std::uint8_t>(~(unsigned(_mm256_movemask_pd(good_lo)) | (unsigned(_mm256_movemask_pd(good_hi)) << 4)));
			}
		}

		template<function f, unsigned nbits, unsigned es, typename bt, typename Single>
		inline void transform(std::size_t n, const posit<nbits, es, bt>* a, posit<nbits, es, bt>* r, Single single) {
			using Posit = posit<nbits, es, bt>;
			constexpr std::size_t block = 256u;
			std::uint8_t open[block / 8u];
			Posit arguments[block], results[8];
			for (std::size_t i = 0; i < n; i += block) {
				const std::size_t count = (n - i < block) ? n - i : block, whole = count / 8u, rest = count % 8u;
				const Posit* x = a + i;
				if (a == r) {   // the results overwrite the arguments, some of which are needed again
					std::memcpy(static_cast<void*>(arguments), a + i, count * sizeof(Posit));
					x = arguments;
				}
				approximate<f>(whole, x, r + i, open);
				if (rest != 0u) {
					Posit last[8];
					for (std::size_t k = 0; k < 8u; ++k) last[k] = x[8u * whole + ((k < rest) ? k : 0u)];
					approximate<f>(1u, last, results, open + whole);
					std::memcpy(static_cast<void*>(r + i + 8u * whole), results, rest * sizeof(Posit));
					open[whole] = static_cast<std::uint8_t>(open[whole] & ((1u << rest) - 1u));
				}
				for (std::size_t g = 0; 8u * g < count; ++g) {
					for (unsigned left = open[g]; left != 0u; left &= left - 1u) {
						const std::size_t k = 8u * g + std::size_t(std::countr_zero(left));
						r[i + k] = single(x[k]);
					}
				}
			}
		}
	}
#endif // POSIT_BATCH_AVX2

	/// r[i] = f(a[i]) for f = exp, exp2, exp10, expm1, log, log2, log10, log1p, sin, cos, tan, asin, acos, atan, sinh, cosh,
	/// tanh, asinh, acosh, atanh
	#define POSIT_BATCH_FUNCTION(f)                                                                            \
	template<unsigned nbits, unsigned es, typename bt>                                                         \
	inline void f(std::size_t n, const posit<nbits, es, bt>* a, posit<nbits, es, bt>* r) {                     \
		const auto single = [](const posit<nbits, es, bt>& x) { return sw::universal::f(x); };                 \
		POSIT_BATCH_VECTORS(f)                                                                                 \
		for (std::size_t i = 0; i < n; ++i) r[i] = single(a[i]);                                               \
	}
#if POSIT_BATCH_AVX2
	#define POSIT_BATCH_VECTORS(f)                                                                             \
		if constexpr (functions::vectors<nbits, es, bt>) {                                                     \
			if (n >= 4u && available()) { functions::transform<functions::function::f>(n, a, r, single); return; } \
		}
#else
	#define POSIT_BATCH_VECTORS(f)
#endif
	POSIT_BATCH_FUNCTION(exp)   POSIT_BATCH_FUNCTION(exp2)  POSIT_BATCH_FUNCTION(exp10) POSIT_BATCH_FUNCTION(expm1)
	POSIT_BATCH_FUNCTION(log)   POSIT_BATCH_FUNCTION(log2)  POSIT_BATCH_FUNCTION(log10) POSIT_BATCH_FUNCTION(log1p)
	POSIT_BATCH_FUNCTION(sin)   POSIT_BATCH_FUNCTION(cos)   POSIT_BATCH_FUNCTION(tan)
	POSIT_BATCH_FUNCTION(asin)  POSIT_BATCH_FUNCTION(acos)  POSIT_BATCH_FUNCTION(atan)
	POSIT_BATCH_FUNCTION(sinh)  POSIT_BATCH_FUNCTION(cosh)  POSIT_BATCH_FUNCTION(tanh)
	POSIT_BATCH_FUNCTION(asinh) POSIT_BATCH_FUNCTION(acosh) POSIT_BATCH_FUNCTION(atanh)
	#undef POSIT_BATCH_FUNCTION
	#undef POSIT_BATCH_VECTORS

}}} // namespace sw::universal::posit_batch
