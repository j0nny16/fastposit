#pragma once
// numbers.hpp: several native numbers that compute as one
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// numbers<vector_lanes<Real>> holds 16 floats or 8 doubles, one for each of as many neighbors in an array, and
// numbers<one_lane<Real>> a single one. Both have the operators of a number, so a formula that is written once
// computes one element or many: approximate.hpp uses it for loops over arrays of posits.
//
// Both give the same results, bit for bit, with every compiler: each operation is rounded as IEEE 754 demands, and no
// compiler may fuse a product into a sum on its own. fma() does.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <universal/number/posit/posit.hpp>
#include <universal/number/posit/batch/vector_codec.hpp>

#if defined(__FAST_MATH__) || defined(_M_FP_FAST) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error "native numbers in place of posits need floating-point arithmetic as it is written, with NaN: compile without -ffast-math"
#endif

namespace sw { namespace universal { namespace posit_approximate {

// Keeps a compiler from looking through a product into the sum that takes it
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__SSE2__))
#define POSIT_LANES_ROUNDED(x) __asm__("" : "+x"(x))
#elif defined(__GNUC__) && defined(__aarch64__)
#define POSIT_LANES_ROUNDED(x) __asm__("" : "+w"(x))
#elif defined(__GNUC__)
#define POSIT_LANES_ROUNDED(x) __asm__("" : "+m"(x))
#else
#define POSIT_LANES_ROUNDED(x) static_cast<void>(0)
#endif

// A statement for the only part of a number, or for both. A loop would stay one where a compiler does not unroll
#define POSIT_LANES_ONCE(...)  { constexpr int i = 0; __VA_ARGS__ }
#define POSIT_LANES_TWICE(...) { constexpr int i = 0; __VA_ARGS__ } { constexpr int i = 1; __VA_ARGS__ }

// The operations on numbers V and masks M. They read the same for one number and for vectors, but those for vectors
// need a target attribute: gcc splits the vectors of a function without AVX in halves before it looks where the function
// is used. For the same reason nothing but these functions touches a vector, and they take references.
// An infinite quotient is NaN, as a division by zero is a NaR for all that follows
#define POSIT_LANES_OPERATIONS(attribute, each)                                                                                    \
		attribute static inline void set(V& r, Real x) noexcept { each(r.part[i] = x - real{};) }                                  \
		attribute static inline void add(V& r, const V& a, const V& b) noexcept { each(r.part[i] = a.part[i] + b.part[i];) }        \
		attribute static inline void sub(V& r, const V& a, const V& b) noexcept { each(r.part[i] = a.part[i] - b.part[i];) }        \
		attribute static inline void mul(V& r, const V& a, const V& b) noexcept { each(real t = a.part[i] * b.part[i]; POSIT_LANES_ROUNDED(t); r.part[i] = t;) } \
		attribute static inline void div(V& r, const V& a, const V& b) noexcept { each(real t = a.part[i] / b.part[i]; r.part[i] = t + (t - t);) } \
		attribute static inline void less(M& r, const V& a, const V& b) noexcept { each(r.part[i] = a.part[i] < b.part[i];) }       \
		attribute static inline void less_equal(M& r, const V& a, const V& b) noexcept { each(r.part[i] = a.part[i] <= b.part[i];) } \
		attribute static inline void equal(M& r, const V& a, const V& b) noexcept { each(r.part[i] = a.part[i] == b.part[i];) }     \
		attribute static inline void both(M& r, const M& a, const M& b) noexcept { each(r.part[i] = a.part[i] & b.part[i];) }       \
		attribute static inline void either(M& r, const M& a, const M& b) noexcept { each(r.part[i] = a.part[i] | b.part[i];) }     \
		attribute static inline void opposite(M& r, const M& a) noexcept { each(r.part[i] = a.part[i] == flags{};) }                \
		attribute static inline void select(V& r, const M& m, const V& a, const V& b) noexcept { each(r.part[i] = m.part[i] ? a.part[i] : b.part[i];) }

	/// One number at a time
	template<typename Native>
	struct one_lane {
		using Real  = Native;
		using real  = Real;
		using flags = bool;
		struct V { real part[1]; };
		struct M { flags part[1]; };
		static constexpr std::size_t size = 1;
		POSIT_LANES_OPERATIONS(, POSIT_LANES_ONCE)
		static inline void sqrt(V& r, const V& a) noexcept { r.part[0] = std::sqrt(a.part[0]); }
		static inline void fma(V& r, const V& a, const V& b, const V& c) noexcept { r.part[0] = std::fma(a.part[0], b.part[0], c.part[0]); }
	};

#if POSIT_BATCH_AVX2
	/// Two vectors of 32 bytes: with one, or with vectors at multiples of 32 bytes, the way to pass them as arguments would depend
	/// on AVX and on the version of the compiler, and gcc says so each time
	template<typename Native>
	struct vector_lanes {
		using Real = Native;
		using flag = std::conditional_t<sizeof(Real) == 4u, std::int32_t, std::int64_t>;
		typedef Real real __attribute__((vector_size(32), aligned(16)));
		typedef flag flags __attribute__((vector_size(32), aligned(16)));
		struct V { real part[2]; };          // clang forgets that a vector lies at a multiple of 16 bytes only, but for a member
		struct M { flags part[2]; };
		static constexpr std::size_t size = 64u / sizeof(Real);
		POSIT_LANES_OPERATIONS(POSIT_AVX2, POSIT_LANES_TWICE)
		POSIT_AVX2 static inline void sqrt(V& r, const V& a) noexcept {
			if constexpr (sizeof(Real) == 4u) { POSIT_LANES_TWICE(r.part[i] = _mm256_sqrt_ps(a.part[i]);) }
			else { POSIT_LANES_TWICE(r.part[i] = _mm256_sqrt_pd(a.part[i]);) }
		}
		POSIT_AVX2 static inline void fma(V& r, const V& a, const V& b, const V& c) noexcept {
			if constexpr (sizeof(Real) == 4u) { POSIT_LANES_TWICE(r.part[i] = _mm256_fmadd_ps(a.part[i], b.part[i], c.part[i]);) }
			else { POSIT_LANES_TWICE(r.part[i] = _mm256_fmadd_pd(a.part[i], b.part[i], c.part[i]);) }
		}
	};
#endif

	/// Native numbers side by side. A number, or a posit, stands for the same value in all places
	template<typename L>
	class numbers : public L::V {
	public:
		using Real = typename L::Real;
		static constexpr std::size_t size = L::size;

		/// What a comparison gives, for select()
		struct mask : L::M {
			POSIT_NATIVE_INLINE friend mask operator&(const mask& a, const mask& b) noexcept { mask r; L::both(r, a, b); return r; }
			POSIT_NATIVE_INLINE friend mask operator|(const mask& a, const mask& b) noexcept { mask r; L::either(r, a, b); return r; }
			POSIT_NATIVE_INLINE friend mask operator!(const mask& a) noexcept { mask r; L::opposite(r, a); return r; }
		};

		numbers() = default;
		POSIT_NATIVE_INLINE numbers(Real x) noexcept { L::set(*this, x); }
		template<typename T> requires (std::is_arithmetic_v<T> && !std::is_same_v<T, Real>)
		POSIT_NATIVE_INLINE numbers(T x) noexcept : numbers(Real(x)) {}
		template<unsigned nbits, unsigned es, typename bt>
		POSIT_NATIVE_INLINE numbers(const posit<nbits, es, bt>& x) noexcept : numbers(Real(x)) {}

		POSIT_NATIVE_INLINE friend numbers operator+(const numbers& a, const numbers& b) noexcept { numbers r; L::add(r, a, b); return r; }
		POSIT_NATIVE_INLINE friend numbers operator-(const numbers& a, const numbers& b) noexcept { numbers r; L::sub(r, a, b); return r; }
		POSIT_NATIVE_INLINE friend numbers operator*(const numbers& a, const numbers& b) noexcept { numbers r; L::mul(r, a, b); return r; }
		POSIT_NATIVE_INLINE friend numbers operator/(const numbers& a, const numbers& b) noexcept { numbers r; L::div(r, a, b); return r; }
		POSIT_NATIVE_INLINE friend numbers operator-(const numbers& a) noexcept { return numbers(Real(-0.0)) - a; }
		POSIT_NATIVE_INLINE numbers& operator+=(const numbers& b) noexcept { return *this = *this + b; }
		POSIT_NATIVE_INLINE numbers& operator-=(const numbers& b) noexcept { return *this = *this - b; }
		POSIT_NATIVE_INLINE numbers& operator*=(const numbers& b) noexcept { return *this = *this * b; }
		POSIT_NATIVE_INLINE numbers& operator/=(const numbers& b) noexcept { return *this = *this / b; }

		POSIT_NATIVE_INLINE friend mask operator<(const numbers& a, const numbers& b) noexcept { mask r; L::less(r, a, b); return r; }
		POSIT_NATIVE_INLINE friend mask operator<=(const numbers& a, const numbers& b) noexcept { mask r; L::less_equal(r, a, b); return r; }
		POSIT_NATIVE_INLINE friend mask operator==(const numbers& a, const numbers& b) noexcept { mask r; L::equal(r, a, b); return r; }
		POSIT_NATIVE_INLINE friend mask operator!=(const numbers& a, const numbers& b) noexcept { return !(a == b); }
		POSIT_NATIVE_INLINE friend mask operator>(const numbers& a, const numbers& b) noexcept { return b < a; }
		POSIT_NATIVE_INLINE friend mask operator>=(const numbers& a, const numbers& b) noexcept { return b <= a; }

		/// a where the mask is true, else b
		POSIT_NATIVE_INLINE friend numbers select(const mask& m, const numbers& a, const numbers& b) noexcept { numbers r; L::select(r, m, a, b); return r; }
		/// a b + c, rounded once
		POSIT_NATIVE_INLINE friend numbers fma(const numbers& a, const numbers& b, const numbers& c) noexcept { numbers r; L::fma(r, a, b, c); return r; }
		/// a b + c d, where c d is rounded first
		POSIT_NATIVE_INLINE friend numbers fmma(const numbers& a, const numbers& b, const numbers& c, const numbers& d) noexcept { return fma(a, b, c * d); }
		POSIT_NATIVE_INLINE friend numbers sqrt(const numbers& a) noexcept { numbers r; L::sqrt(r, a); return r; }
		POSIT_NATIVE_INLINE friend numbers abs(const numbers& a) noexcept { return select(a < numbers(Real(0)), -a, a); }
		/// NaN if one of the two is
		POSIT_NATIVE_INLINE friend numbers min(const numbers& a, const numbers& b) noexcept { return select(b == b, select(b < a, b, a), b); }
		POSIT_NATIVE_INLINE friend numbers max(const numbers& a, const numbers& b) noexcept { return select(b == b, select(a < b, b, a), b); }
	};

#undef POSIT_LANES_OPERATIONS
#undef POSIT_LANES_TWICE
#undef POSIT_LANES_ONCE
#undef POSIT_LANES_ROUNDED

}}} // namespace sw::universal::posit_approximate
