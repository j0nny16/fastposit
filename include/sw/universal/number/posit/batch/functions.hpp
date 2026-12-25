#pragma once
// functions.hpp: a mathematical function of every element of a posit array
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// The kernels are those of the functions of one posit (math/kernels.hpp), and so is the test whether they decide the
// result: 16-bit posits go through them as sixteen floats, those of 32 bits as eight doubles. Elements that stay open go
// to the function of one posit, which also gives all results on other processors, for other configurations and for a few
// elements only. So every result is the one of the function of one posit. Up to 10 bits that is a table, and faster than
// vectors.
//
// The arrays may be the same, but must not overlap otherwise.
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>
#include <universal/number/posit/batch/elementwise.hpp>
#include <universal/number/posit/math/native_functions.hpp>
#include <universal/number/posit/mathlib.hpp>

#if POSIT_BATCH_AVX2
namespace sw { namespace universal { namespace posit_functions {

	/////////////////////////////////////////////////////////////////////////////////
	// lanes for the kernels

	struct four_doubles {
		using V = __m256d;
		static constexpr bool array  = true;
		static constexpr int  steps  = 1;
		static constexpr bool tables = false;

		POSIT_AVX2_INLINE static __m256i bits(V x) noexcept { return _mm256_castpd_si256(x); }
		POSIT_AVX2_INLINE static V number(__m256i b) noexcept { return _mm256_castsi256_pd(b); }
		POSIT_AVX2_INLINE static __m256i integers(word c) noexcept { return _mm256_set1_epi64x(static_cast<long long>(c)); }

		POSIT_AVX2_INLINE static V set(double c) noexcept { return _mm256_set1_pd(c); }
		POSIT_AVX2_INLINE static V fma(V a, V b, V c) noexcept { return _mm256_fmadd_pd(a, b, c); }
		POSIT_AVX2_INLINE static V fnma(V a, V b, V c) noexcept { return _mm256_fnmadd_pd(a, b, c); }
		POSIT_AVX2_INLINE static V sqrt(V a) noexcept { return _mm256_sqrt_pd(a); }
		POSIT_AVX2_INLINE static V floor(V a) noexcept { return _mm256_floor_pd(a); }
		POSIT_AVX2_INLINE static V ceil(V a) noexcept { return _mm256_ceil_pd(a); }
		POSIT_AVX2_INLINE static V trunc(V a) noexcept { return _mm256_round_pd(a, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC); }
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

	struct eight_floats {
		using V = __m256;
		static constexpr bool array  = true;
		static constexpr int  steps  = 1;
		static constexpr bool tables = false;

		POSIT_AVX2_INLINE static __m256i bits(V x) noexcept { return _mm256_castps_si256(x); }
		POSIT_AVX2_INLINE static V number(__m256i b) noexcept { return _mm256_castsi256_ps(b); }
		POSIT_AVX2_INLINE static __m256i integers(std::uint32_t c) noexcept { return _mm256_set1_epi32(static_cast<int>(c)); }

		POSIT_AVX2_INLINE static V set(double c) noexcept { return _mm256_set1_ps(static_cast<float>(c)); }
		POSIT_AVX2_INLINE static V fma(V a, V b, V c) noexcept { return _mm256_fmadd_ps(a, b, c); }
		POSIT_AVX2_INLINE static V fnma(V a, V b, V c) noexcept { return _mm256_fnmadd_ps(a, b, c); }
		POSIT_AVX2_INLINE static V sqrt(V a) noexcept { return _mm256_sqrt_ps(a); }
		POSIT_AVX2_INLINE static V floor(V a) noexcept { return _mm256_floor_ps(a); }
		POSIT_AVX2_INLINE static V ceil(V a) noexcept { return _mm256_ceil_ps(a); }
		POSIT_AVX2_INLINE static V trunc(V a) noexcept { return _mm256_round_ps(a, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC); }
		POSIT_AVX2_INLINE static V abs(V a) noexcept { return _mm256_andnot_ps(_mm256_set1_ps(-0.0f), a); }
		POSIT_AVX2_INLINE static V min(V a, V b) noexcept { return _mm256_min_ps(a, b); }
		POSIT_AVX2_INLINE static V max(V a, V b) noexcept { return _mm256_max_ps(a, b); }
		POSIT_AVX2_INLINE static V copysign(V a, V b) noexcept { return _mm256_or_ps(a, _mm256_and_ps(_mm256_set1_ps(-0.0f), b)); }
		POSIT_AVX2_INLINE static V less(V a, V b) noexcept { return _mm256_cmp_ps(a, b, _CMP_LT_OQ); }
		POSIT_AVX2_INLINE static V select(V mask, V a, V b) noexcept { return _mm256_blendv_ps(b, a, mask); }
		POSIT_AVX2_INLINE static V keep(V mask, V a) noexcept { return _mm256_and_ps(mask, a); }
		POSIT_AVX2_INLINE static V drop(V mask, V a) noexcept { return _mm256_andnot_ps(mask, a); }
		POSIT_AVX2_INLINE static V if_less(V a, V b, V y) noexcept { return _mm256_or_ps(y, _mm256_cmp_ps(a, b, _CMP_NLT_UQ)); }
		POSIT_AVX2_INLINE static V flip_odd(V x, V k) noexcept { return _mm256_xor_ps(x, number(_mm256_slli_epi32(bits(k), 31))); }
		POSIT_AVX2_INLINE static void swap_odd(V& a, V& b, V k) noexcept {
			const __m256i odd = _mm256_srai_epi32(_mm256_slli_epi32(bits(k), 31), 31);
			const V change = _mm256_and_ps(_mm256_xor_ps(a, b), number(odd));
			a = _mm256_xor_ps(a, change);
			b = _mm256_xor_ps(b, change);
		}
		POSIT_AVX2_INLINE static V power(V k) noexcept { return number(_mm256_add_epi32(_mm256_slli_epi32(bits(k), 23), integers(127u << 23))); }
		POSIT_AVX2_INLINE static V split(V x, V& e, V& m) noexcept {
			const __m256i from = _mm256_sub_epi32(bits(x), integers(0x3F3504F3u));                // sqrt(1/2)
			const __m256i exponent = _mm256_and_si256(from, integers(0x1FFu << 23));
			e = _mm256_cvtepi32_ps(_mm256_srai_epi32(from, 23));
			m = number(_mm256_sub_epi32(bits(x), exponent));
			return number(_mm256_sub_epi32(integers(127u << 23), exponent));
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
		using posit_functions::word;

		template<unsigned nbits, unsigned es, typename bt>
		inline constexpr bool vectors = vectorizable<nbits, es, bt> && posit_native::supported<nbits, es>;

		// Whether floats serve: every result that is not a posit must still be a number, up to 2^99, and an addend for it
		template<unsigned nbits, unsigned es>
		inline constexpr bool in_floats = nbits == 16u && es <= 2u;

		// a mask of ones for a gather. The compiler must not see that it is one: see decode_ps
		POSIT_AVX2_INLINE __m256i all_lanes() noexcept {
			__m256i all = _mm256_set1_epi32(-1);
			__asm__("" : "+x"(all));
			return all;
		}

		/////////////////////////////////////////////////////////////////////////////////
		// Values of posits. A magnitude is a run of ones or of zeros, and then the exponent bits and the fraction. With the
		// run moved to the top, let y be the bits as an integer. Converted to a floating-point number, y or for a run of
		// ones -y has the length of the run in its exponent, and what follows the run just below, where the number has its
		// fraction. Both are linear in the bits of the number, so shifting them by es and adding a constant gives the value

		// eight encodings of 16 bits in the upper halves of lanes, the lower halves 0, as floats. NaR is a NaN
		template<unsigned es>
		POSIT_AVX2_INLINE __m256 values(__m256i x) noexcept {
			const __m256i y = _mm256_slli_epi32(_mm256_abs_epi32(x), 1);
			__m256i run = _mm256_castps_si256(_mm256_cvtepi32_ps(_mm256_abs_epi32(y)));      // of 2^31, for 1, it is negative
			if constexpr (es == 0u) run = _mm256_and_si256(run, _mm256_set1_epi32(0x7FFFFFFF));
			run = _mm256_sign_epi32(_mm256_sub_epi32(run, _mm256_set1_epi32((127 + 31) << 23)), y);
			const __m256i size    = _mm256_add_epi32(_mm256_slli_epi32(run, int(es)), _mm256_set1_epi32(127 << 23));
			const __m256i top     = _mm256_set1_epi32(int(0x80000000u));
			const __m256i nonzero = _mm256_andnot_si256(_mm256_cmpeq_epi32(y, _mm256_setzero_si256()), size);
			const __m256i nar     = _mm256_cmpeq_epi32(x, top);
			return _mm256_castsi256_ps(_mm256_or_si256(_mm256_or_si256(nonzero, _mm256_and_si256(x, top)), nar));
		}
		// four encodings of 32 bits as doubles
		template<unsigned es>
		POSIT_AVX2_INLINE __m256d values(__m128i x) noexcept {
			constexpr word one = word(1023) << 52, whole = word(1023 + 31) << (52 + es);        // of 1, and of a run of length 0
			const __m256i signed_run = _mm256_castpd_si256(_mm256_cvtepi32_pd(_mm_slli_epi32(_mm_abs_epi32(x), 1)));
			const __m256i ones    = _mm256_cmpgt_epi64(_mm256_setzero_si256(), signed_run);
			const __m256i special = _mm256_cmpeq_epi64(_mm256_setzero_si256(), signed_run);
			__m256i run = _mm256_slli_epi64(signed_run, int(es));
			if constexpr (es == 0u) run = _mm256_and_si256(run, _mm256_set1_epi64x(0x7FFFFFFFFFFFFFFF));
			// run - whole + one, or for a run of ones whole - run + one
			const __m256i constant = _mm256_add_epi64(_mm256_set1_epi64x(static_cast<long long>(one - whole)),
				_mm256_and_si256(ones, _mm256_set1_epi64x(static_cast<long long>(2u * whole + 1u))));
			const __m256i size = _mm256_add_epi64(_mm256_xor_si256(run, ones), constant);
			// 0 and NaR have no run. Their encodings, extended to 64 bits, are a zero and a NaN
			const __m256i wide = _mm256_cvtepi32_epi64(x);
			const __m256i kept = _mm256_or_si256(special, _mm256_set1_epi64x(static_cast<long long>(word(1) << 63)));
			return _mm256_castsi256_pd(_mm256_or_si256(_mm256_andnot_si256(special, size), _mm256_and_si256(wide, kept)));
		}

		/////////////////////////////////////////////////////////////////////////////////
		// Rounding, and whether an error of the function value could change the result

		// posit_native::rounding for floats: the number to add, by the 9 leading bits of a float
		template<unsigned nbits, unsigned es>
		struct float_rounding_table {
			float addend[512];

			constexpr float_rounding_table() noexcept : addend{} {
				for (int i = 0; i < 512; ++i) {
					const int exponent = i & 255;
					addend[i] = std::bit_cast<float>(0x7FC00000u);
					if (exponent == 255) continue;
					// the exponent and the encoding that the double has. Zero is the only number with the exponent 0
					const word wide = std::bit_cast<word>(posit_native::rounding<nbits, es>.addend[((i >> 8) << 11) + ((exponent == 0) ? 0 : exponent - 127 + 1023)]);
					const int  binade = (exponent == 0) ? 0 : int(wide >> 52) - 1023 - 52 + 23;
					const auto first  = std::int64_t(wide & ((word(1) << 52) - 1u)) - (std::int64_t(1) << 51);
					if (binade > 127) continue;
					addend[i] = std::bit_cast<float>(std::uint32_t(std::int64_t((binade + 127) << 23) + (1 << 22) + first));
				}
			}
		};
		template<unsigned nbits, unsigned es> inline constexpr float_rounding_table<nbits, es> float_rounding{};

		// posit_functions::decided for eight floats: sums with the encodings in their lowest bits. The mask tells which hold
		template<unsigned nbits, unsigned es>
		POSIT_AVX2_INLINE __m256 decided(__m256 y, float tolerance, __m256& sums) noexcept {
			constexpr const float* table = float_rounding<nbits, es>.addend;        // a name without commas: clang's gathers are macros
			const __m256 addend = _mm256_mask_i32gather_ps(_mm256_setzero_ps(), table, _mm256_srli_epi32(_mm256_castps_si256(y), 23), _mm256_castsi256_ps(all_lanes()), 4);
			sums = _mm256_fmadd_ps(y, _mm256_set1_ps(1.0f + tolerance), addend);
			return _mm256_cmp_ps(sums, _mm256_fmadd_ps(y, _mm256_set1_ps(1.0f - tolerance), addend), _CMP_EQ_OQ);
		}
		// and for four doubles
		template<unsigned nbits, unsigned es>
		POSIT_AVX2_INLINE __m256d decided(__m256d y, double tolerance, __m256d& sums) noexcept {
			constexpr const double* table = posit_native::rounding<nbits, es>.addend;
			const __m256d addend = _mm256_mask_i64gather_pd(_mm256_setzero_pd(), table, _mm256_srli_epi64(_mm256_castpd_si256(y), 52), _mm256_castsi256_pd(all_lanes()), 8);
			sums = _mm256_fmadd_pd(y, _mm256_set1_pd(1.0 + tolerance), addend);
			return _mm256_cmp_pd(sums, _mm256_fmadd_pd(y, _mm256_set1_pd(1.0 - tolerance), addend), _CMP_EQ_OQ);
		}

		// What a kernel returns is within this of the function value, relative. The errors of those for floats are known for
		// all arguments, the 65536 encodings of each of the three configurations. The largest is 2^-22.42, of log10, among
		// the functions with the first bound, and 2^-21.93, of asin, among those with the second: both bounds are a third
		// larger. For doubles see math/native_functions.hpp
		template<function f, precision level>
		inline constexpr double tolerance = posit_functions::tolerance<posit_functions::correct_bits<level>>;
		template<function f>
		inline constexpr double tolerance<f, precision::single> = (f == function::asin || f == function::tan || f == function::asinh) ? 0x1.8p-22 : 0x1p-22;
		template<function f>
		inline constexpr bool exact = f == function::floor || f == function::ceil || f == function::trunc || f == function::round;

		/////////////////////////////////////////////////////////////////////////////////
		// A block of posits goes through three loops: read, evaluate, round. In one loop the steps for an element would wait
		// for each other over a hundred cycles, and a processor that looks ahead over a hundred steps had nothing else to do

		inline constexpr std::size_t block = 256u;

		// Posits are read and rounded in groups. Those in floats have 16 bits, and a group is 16 of them, the ones with even
		// numbers in one register and the others in a second: an encoding is in the upper half of a 32-bit lane then, and
		// nothing has to cross a register. In doubles a group is 8
		template<typename Real> inline constexpr std::size_t group = std::is_same_v<Real, float> ? 16u : 8u;

		// the place of element k of a group in the block of values
		template<typename Real>
		constexpr std::size_t place(std::size_t k) noexcept { return std::is_same_v<Real, float> ? k / 2u + 8u * (k % 2u) : k; }

		// the values x of posits a
		template<unsigned nbits, unsigned es, typename bt>
		POSIT_AVX2_INLINE void read(std::size_t groups, const posit<nbits, es, bt>* a, float* x) noexcept {
			for (std::size_t g = 0; g < groups; ++g) {
				const __m256i u = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 16u * g));
				_mm256_store_ps(x + 16u * g, values<es>(_mm256_slli_epi32(u, 16)));
				_mm256_store_ps(x + 16u * g + 8u, values<es>(_mm256_and_si256(u, _mm256_set1_epi32(int(0xFFFF0000u)))));
			}
		}
		template<unsigned nbits, unsigned es, typename bt>
		POSIT_AVX2_INLINE void read(std::size_t groups, const posit<nbits, es, bt>* a, double* x) noexcept {
			for (std::size_t g = 0; g < groups; ++g) {
				eight_doubles v;
				if constexpr (nbits == 32u) {
					const __m128i* p = reinterpret_cast<const __m128i*>(a + 8u * g);
					v = { values<es>(_mm_loadu_si128(p)), values<es>(_mm_loadu_si128(p + 1)) };
				}
				else v = decode_pd<nbits, es>(load_encodings<nbits>(a + 8u * g));
				_mm256_store_pd(x + 8u * g, v.lo);
				_mm256_store_pd(x + 8u * g + 4u, v.hi);
			}
		}

		// r is the posits next to y, except where bits of an element are set in open, one word for a group: numbers that
		// close to y round to others. An element of a group of 16 has two bits
		template<unsigned nbits, unsigned es, typename bt>
		POSIT_AVX2_INLINE void round(std::size_t groups, const float* y, double error, posit<nbits, es, bt>* r, std::uint32_t* open) noexcept {
			for (std::size_t g = 0; g < groups; ++g) {
				__m256 even, odd;
				const __m256i good_even = _mm256_castps_si256(decided<nbits, es>(_mm256_load_ps(y + 16u * g), float(error), even));
				const __m256i good_odd  = _mm256_castps_si256(decided<nbits, es>(_mm256_load_ps(y + 16u * g + 8u), float(error), odd));
				_mm256_storeu_si256(reinterpret_cast<__m256i*>(r + 16u * g), _mm256_blend_epi16(_mm256_castps_si256(even), _mm256_slli_epi32(_mm256_castps_si256(odd), 16), 0xAA));
				open[g] = ~std::uint32_t(_mm256_movemask_epi8(_mm256_blend_epi16(good_even, good_odd, 0xAA)));
			}
		}
		template<unsigned nbits, unsigned es, typename bt>
		POSIT_AVX2_INLINE void round(std::size_t groups, const double* y, double error, posit<nbits, es, bt>* r, std::uint32_t* open) noexcept {
			for (std::size_t g = 0; g < groups; ++g) {
				__m256d lo, hi;
				const __m256d good_lo = decided<nbits, es>(_mm256_load_pd(y + 8u * g), error, lo);
				const __m256d good_hi = decided<nbits, es>(_mm256_load_pd(y + 8u * g + 4u), error, hi);
				const __m256 low_halves = _mm256_shuffle_ps(_mm256_castpd_ps(lo), _mm256_castpd_ps(hi), 0x88);
				store_encodings<nbits>(r + 8u * g, _mm256_permute4x64_epi64(_mm256_castps_si256(low_halves), 0xD8));
				open[g] = 0xFFu ^ (unsigned(_mm256_movemask_pd(good_lo)) | (unsigned(_mm256_movemask_pd(good_hi)) << 4));
			}
		}

		// y = f(x...) for blocks x
		template<function f, precision level, typename... Blocks>
		POSIT_AVX2_INLINE void evaluate(std::size_t n, float* y, const Blocks&... x) noexcept {
			for (std::size_t i = 0; i < n; i += 8u) _mm256_store_ps(y + i, posit_functions::vector::kernels<posit_functions::eight_floats, level>::template of<f>(_mm256_load_ps(x + i)...));
		}
		template<function f, precision level, typename... Blocks>
		POSIT_AVX2_INLINE void evaluate(std::size_t n, double* y, const Blocks&... x) noexcept {
			for (std::size_t i = 0; i < n; i += 4u) _mm256_store_pd(y + i, posit_functions::vector::kernels<posit_functions::four_doubles, level>::template of<f>(_mm256_load_pd(x + i)...));
		}

		// what a function reads: an array, or one value for all elements, which is in the block of values from the start
		template<typename Posit>
		struct elements {
			const Posit* p;
			const Posit& operator[](std::size_t i) const noexcept { return p[i]; }
			elements from(std::size_t i) const noexcept { return { p + i }; }
			template<typename Real>
			void start(Real*) const noexcept {}
			template<typename Real>
			POSIT_AVX2_INLINE void values_to(std::size_t groups, Real* x) const noexcept { read(groups, p, x); }
		};
		template<typename Posit>
		struct one_value {
			const Posit v;
			const Posit& operator[](std::size_t) const noexcept { return v; }
			one_value from(std::size_t) const noexcept { return *this; }
			template<typename Real>
			void start(Real* x) const noexcept { for (std::size_t i = 0; i < block; ++i) x[i] = Real(posit_native::to_double<Posit::nbits, Posit::es>(v.code())); }
			template<typename Real>
			POSIT_AVX2_INLINE void values_to(std::size_t, Real*) const noexcept {}
		};

		// r[i] = f(a[i]...) for whole groups, at most a block, except for the elements in open. The arguments' values go to x
		template<function f, precision level, typename Real, typename Posit, std::size_t... j, typename... Arguments>
		POSIT_AVX2 inline void approximate(std::index_sequence<j...>, std::size_t groups, Real (*x)[block], Posit* r, std::uint32_t* open, const Arguments&... a) noexcept {
			alignas(32) Real y[block];
			(a.values_to(groups, x[j]), ...);
			evaluate<f, level>(group<Real> * groups, y, x[j]...);
			round(groups, y, exact<f> ? 0.0 : tolerance<f, level>, r, open);
		}

		// r[k] = single(a[k]...) for the open elements of a group. Their values are in x: a may be r
		template<typename Real, typename Posit, typename Single, std::size_t... j>
		inline void complete(std::index_sequence<j...>, std::uint32_t open, std::size_t first, const Real (*x)[block], Posit* r, Single single) {
			constexpr unsigned bits = std::is_same_v<Real, float> ? 2u : 1u;
			while (open != 0u) {
				const unsigned k = unsigned(std::countr_zero(open)) / bits;
				open &= ~(((1u << bits) - 1u) << (bits * k));
				Posit argument[sizeof...(j)];
				(argument[j].setbits(posit_native::from_double<Posit::nbits, Posit::es>(double(x[j][first + place<Real>(k)]))), ...);
				r[k] = single(argument[j]...);
			}
		}

		// r[i] = f(a[i]...), which single computes for one element
		template<function f, precision level, typename Real, typename Posit, typename Single, typename... Arguments>
		inline void transform(std::size_t n, Posit* r, Single single, const Arguments&... a) {
			constexpr std::size_t size = group<Real>;
			constexpr auto each = std::index_sequence_for<Arguments...>{};
			alignas(32) Real x[sizeof...(a)][block];
			std::uint32_t open[block / size];
			{ std::size_t j = 0; (a.start(x[j++]), ...); }
			std::size_t i = 0;
			while (n - i >= size) {
				const std::size_t groups = ((n - i < block) ? n - i : block) / size;
				approximate<f, level>(each, groups, x, r + i, open, a.from(i)...);
				for (std::size_t g = 0; g < groups; ++g) {
					if (open[g] != 0u) complete(each, open[g], size * g, x, r + i + size * g, single);
				}
				i += groups * size;
			}
			if (i < n) {        // a last group, filled up with its first element
				const std::size_t rest = n - i;
				Posit last[sizeof...(a)][size], results[size];
				for (std::size_t k = 0; k < size; ++k) { std::size_t j = 0; ((last[j++][k] = a[i + ((k < rest) ? k : 0u)]), ...); }
				[&]<std::size_t... j>(std::index_sequence<j...>) { approximate<f, level>(each, 1u, x, results, open, elements<Posit>{ last[j] }...); }(each);
				complete(each, open[0], 0u, x, results, single);
				std::memcpy(static_cast<void*>(r + i), results, rest * sizeof(Posit));
			}
		}

		/////////////////////////////////////////////////////////////////////////////////
		// 8-bit posits: the result is one of 256 bytes

		// r[i] = table[a[i]] for whole registers, and returns the number of elements done. A shuffle reads one of 16 bytes by
		// the low half of an index, and gives 0 for an index with the top bit. So row k of the table, less row k - 1, goes
		// to the indices lowered by 16 k: those from this row on add it to what they have, and end with their own row. The
		// upper half of the table does the same with the top bit of the indices inverted
		POSIT_AVX2 inline std::size_t look_up(std::size_t n, const void* a, void* r, const std::uint8_t* table) noexcept {
			__m256i row[16];
			for (int k = 15; k >= 0; --k) {
				row[k] = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(table + 16 * k)));
				if (k % 8 != 7) row[k + 1] = _mm256_xor_si256(row[k + 1], row[k]);
			}
			const __m256i step = _mm256_set1_epi8(16);
			const auto* from = static_cast<const std::uint8_t*>(a);
			auto*       to   = static_cast<std::uint8_t*>(r);
			std::size_t i = 0;
			for (; n - i >= 32u; i += 32u) {
				__m256i low = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(from + i)), high = _mm256_xor_si256(low, _mm256_set1_epi8(-128));
				__m256i sum = _mm256_xor_si256(_mm256_shuffle_epi8(row[0], low), _mm256_shuffle_epi8(row[8], high));
				#pragma GCC unroll 8
				for (int k = 1; k < 8; ++k) {
					low  = _mm256_subs_epi8(low, step);
					high = _mm256_subs_epi8(high, step);
					sum  = _mm256_xor_si256(sum, _mm256_xor_si256(_mm256_shuffle_epi8(row[k], low), _mm256_shuffle_epi8(row[8 + k], high)));
				}
				_mm256_storeu_si256(reinterpret_cast<__m256i*>(to + i), sum);
			}
			return i;
		}
	}
#endif // POSIT_BATCH_AVX2

	/// r[i] = f(a[i]) for f = exp, exp2, exp10, expm1, log, log2, log10, log1p, sin, cos, tan, asin, acos, atan, sinh, cosh,
	/// tanh, asinh, acosh, atanh, floor, ceil, trunc, round
	#define POSIT_BATCH_FUNCTION(f)                                                                            \
	template<unsigned nbits, unsigned es, typename bt>                                                         \
	inline void f(std::size_t n, const posit<nbits, es, bt>* a, posit<nbits, es, bt>* r) {                     \
		using P = posit<nbits, es, bt>;                                                                        \
		const auto single = [](const P& x) { return P(sw::universal::f(x)); };                                 \
		std::size_t i = 0;                                                                                     \
		POSIT_BATCH_UNARY(f)                                                                                   \
		for (; i < n; ++i) r[i] = single(a[i]);                                                                \
	}
	/// r[i] = f(a[i], b[i]), or f(a[i], b) for one value b, for f = pow, atan2, hypot
	#define POSIT_BATCH_FUNCTION_OF_TWO(f)                                                                     \
	template<unsigned nbits, unsigned es, typename bt>                                                         \
	inline void f(std::size_t n, const posit<nbits, es, bt>* a, const posit<nbits, es, bt>* b, posit<nbits, es, bt>* r) { \
		using P = posit<nbits, es, bt>;                                                                        \
		const auto single = [](const P& x, const P& y) { return P(sw::universal::f(x, y)); };                  \
		POSIT_BATCH_BINARY(f, functions::elements<P>{ b })                                                     \
		for (std::size_t i = 0; i < n; ++i) r[i] = single(a[i], b[i]);                                         \
	}                                                                                                          \
	template<unsigned nbits, unsigned es, typename bt>                                                         \
	inline void f(std::size_t n, const posit<nbits, es, bt>* a, const posit<nbits, es, bt>& value, posit<nbits, es, bt>* r) { \
		using P = posit<nbits, es, bt>;                                                                        \
		const auto single = [](const P& x, const P& y) { return P(sw::universal::f(x, y)); };                  \
		const P b = value;   /* which may be an element of r */                                                \
		POSIT_BATCH_BINARY(f, functions::one_value<P>{ b })                                                    \
		for (std::size_t i = 0; i < n; ++i) r[i] = single(a[i], b);                                            \
	}
#if POSIT_BATCH_AVX2
	#define POSIT_BATCH_UNARY(f)                                                                               \
		if constexpr (functions::vectors<nbits, es, bt> && posit_functions::tables<nbits>) {                   \
			if constexpr (nbits == 8u) {                                                                       \
				if (n >= 32u && available()) i = functions::look_up(n, a, r, posit_functions::results<P, std::remove_const_t<decltype(single)>>()); \
			}                                                                                                  \
		}                                                                                                      \
		else if constexpr (functions::vectors<nbits, es, bt>) {                                                \
			using Real = std::conditional_t<functions::in_floats<nbits, es>, float, double>;                   \
			constexpr auto level = functions::in_floats<nbits, es> ? functions::precision::single : posit_functions::first<nbits>; \
			if (n >= 4u && available()) { functions::transform<functions::function::f, level, Real>(n, r, single, functions::elements<P>{ a }); return; } \
		}
	#define POSIT_BATCH_BINARY(f, ...)                                                                         \
		if constexpr (functions::vectors<nbits, es, bt>) {                                                     \
			if (n >= 4u && available()) { functions::transform<functions::function::f, posit_functions::first<nbits>, double>(n, r, single, functions::elements<P>{ a }, __VA_ARGS__); return; } \
		}
#else
	#define POSIT_BATCH_UNARY(f)
	#define POSIT_BATCH_BINARY(f, ...)
#endif
	POSIT_BATCH_FUNCTION(exp)   POSIT_BATCH_FUNCTION(exp2)  POSIT_BATCH_FUNCTION(exp10) POSIT_BATCH_FUNCTION(expm1)
	POSIT_BATCH_FUNCTION(log)   POSIT_BATCH_FUNCTION(log2)  POSIT_BATCH_FUNCTION(log10) POSIT_BATCH_FUNCTION(log1p)
	POSIT_BATCH_FUNCTION(sin)   POSIT_BATCH_FUNCTION(cos)   POSIT_BATCH_FUNCTION(tan)
	POSIT_BATCH_FUNCTION(asin)  POSIT_BATCH_FUNCTION(acos)  POSIT_BATCH_FUNCTION(atan)
	POSIT_BATCH_FUNCTION(sinh)  POSIT_BATCH_FUNCTION(cosh)  POSIT_BATCH_FUNCTION(tanh)
	POSIT_BATCH_FUNCTION(asinh) POSIT_BATCH_FUNCTION(acosh) POSIT_BATCH_FUNCTION(atanh)
	POSIT_BATCH_FUNCTION(floor) POSIT_BATCH_FUNCTION(ceil)  POSIT_BATCH_FUNCTION(trunc) POSIT_BATCH_FUNCTION(round)
	POSIT_BATCH_FUNCTION_OF_TWO(pow) POSIT_BATCH_FUNCTION_OF_TWO(atan2) POSIT_BATCH_FUNCTION_OF_TWO(hypot)
	#undef POSIT_BATCH_FUNCTION
	#undef POSIT_BATCH_FUNCTION_OF_TWO
	#undef POSIT_BATCH_UNARY
	#undef POSIT_BATCH_BINARY

}}} // namespace sw::universal::posit_batch
