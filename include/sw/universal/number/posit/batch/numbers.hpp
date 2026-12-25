#pragma once
// numbers.hpp: several native numbers that compute as one
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// numbers<vector_lanes<Real>> holds 16 floats or 8 doubles, one for each of as many neighbors in an array, and
// numbers<one_lane<Real>> a single one. Both have the operators and functions of a number, so a formula that is
// written once computes one element or many: approximate.hpp uses it for loops over arrays of posits.
//
// Both give the same results, bit for bit, with every compiler: each operation is rounded as IEEE 754 demands, the
// functions consist of such operations, and no compiler may fuse a product into a sum on its own. fma() does.
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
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

// The operations on numbers V, masks M and bits. They read the same for one number and for vectors, but those for vectors
// need a target attribute: gcc splits the vectors of a function without AVX in halves before it looks where the function
// is used. For the same reason nothing but these functions touches a vector, and they take references
#define POSIT_LANES_OPERATIONS(attribute, each)                                                                                    \
		attribute static inline void set(V& r, Real x) noexcept { each(r.part[i] = x - real{};) }                                  \
		attribute static inline void add(V& r, const V& a, const V& b) noexcept { each(r.part[i] = a.part[i] + b.part[i];) }        \
		attribute static inline void sub(V& r, const V& a, const V& b) noexcept { each(r.part[i] = a.part[i] - b.part[i];) }        \
		attribute static inline void mul(V& r, const V& a, const V& b) noexcept { each(real t = a.part[i] * b.part[i]; POSIT_LANES_ROUNDED(t); r.part[i] = t;) } \
		attribute static inline void div(V& r, const V& a, const V& b) noexcept { each(r.part[i] = a.part[i] / b.part[i];) }        \
		attribute static inline void less(M& r, const V& a, const V& b) noexcept { each(r.part[i] = a.part[i] < b.part[i];) }       \
		attribute static inline void less_equal(M& r, const V& a, const V& b) noexcept { each(r.part[i] = a.part[i] <= b.part[i];) } \
		attribute static inline void equal(M& r, const V& a, const V& b) noexcept { each(r.part[i] = a.part[i] == b.part[i];) }     \
		attribute static inline void both(M& r, const M& a, const M& b) noexcept { each(r.part[i] = a.part[i] & b.part[i];) }       \
		attribute static inline void either(M& r, const M& a, const M& b) noexcept { each(r.part[i] = a.part[i] | b.part[i];) }     \
		attribute static inline void opposite(M& r, const M& a) noexcept { each(r.part[i] = a.part[i] == flags{};) }                \
		attribute static inline void select(V& r, const M& m, const V& a, const V& b) noexcept { each(r.part[i] = m.part[i] ? a.part[i] : b.part[i];) } \
		/* 2^k for an integer k in the lowest bits of a number, where adding shift leaves it. Without meaning for a NaN */          \
		attribute static inline void power_of_two(V& r, const V& k) noexcept {                                                     \
			each(r.part[i] = __builtin_bit_cast(real, (__builtin_bit_cast(bits, k.part[i]) << fraction_bits) + one_bits);)         \
		}                                                                                                                          \
		/* x = 2^e m with m in [sqrt(1/2), sqrt(2)), for a positive normal number */                                               \
		attribute static inline void split(V& e, V& m, const V& x) noexcept {                                                      \
			each(const bits u = __builtin_bit_cast(bits, x.part[i]) - root_half + bias;                                            \
				e.part[i] = __builtin_bit_cast(real, (u >> fraction_bits) + shift_bits) - (shift + bias_value);                    \
				m.part[i] = __builtin_bit_cast(real, (u & fraction_mask) + root_half);)                                            \
		}

	/// what the bits of a Real mean
	template<typename Real>
	struct layout {
		static_assert(std::is_same_v<Real, float> || std::is_same_v<Real, double>);
		static constexpr bool single = std::is_same_v<Real, float>;
		using word = std::conditional_t<single, std::uint32_t, std::uint64_t>;
		using flag = std::conditional_t<single, std::int32_t, std::int64_t>;
		static constexpr int  fraction_bits = std::numeric_limits<Real>::digits - 1;
		static constexpr Real shift         = Real(3) * Real(word(1) << (fraction_bits - 1));     // x + shift is an integer
		static constexpr word shift_bits    = std::bit_cast<word>(shift);
		static constexpr word one_bits      = std::bit_cast<word>(Real(1));
		static constexpr word root_half     = std::bit_cast<word>(Real(0.70710678118654752440));
		static constexpr Real bias_value    = Real(single ? 128 : 1024);
		static constexpr word bias          = word(single ? 128 : 1024) << fraction_bits;         // keeps an exponent positive
		static constexpr word fraction_mask = (word(1) << fraction_bits) - 1u;
	};

	/// One number at a time
	template<typename Native>
	struct one_lane : layout<Native> {
		using Real  = Native;
		using real  = Real;
		using flags = bool;
		using bits  = typename layout<Real>::word;
		struct V { real part[1]; };
		struct M { flags part[1]; };
		using layout<Real>::fraction_bits, layout<Real>::shift, layout<Real>::shift_bits, layout<Real>::one_bits, layout<Real>::root_half;
		using layout<Real>::bias, layout<Real>::bias_value, layout<Real>::fraction_mask;
		static constexpr std::size_t size = 1;
		POSIT_LANES_OPERATIONS(, POSIT_LANES_ONCE)
		static inline void sqrt(V& r, const V& a) noexcept { r.part[0] = std::sqrt(a.part[0]); }
		static inline void fma(V& r, const V& a, const V& b, const V& c) noexcept { r.part[0] = std::fma(a.part[0], b.part[0], c.part[0]); }
	};

#if POSIT_BATCH_AVX2
	/// Two vectors of 32 bytes: with one, or with vectors at multiples of 32 bytes, the way to pass them as arguments would depend
	/// on AVX and on the version of the compiler, and gcc says so each time
	template<typename Native>
	struct vector_lanes : layout<Native> {
		using Real = Native;
		typedef Real real __attribute__((vector_size(32), aligned(16)));
		typedef typename layout<Real>::flag flags __attribute__((vector_size(32), aligned(16)));
		typedef typename layout<Real>::word bits __attribute__((vector_size(32), aligned(16)));
		struct V { real part[2]; };          // clang forgets that a vector lies at a multiple of 16 bytes only, but for a member
		struct M { flags part[2]; };
		using layout<Real>::fraction_bits, layout<Real>::shift, layout<Real>::shift_bits, layout<Real>::one_bits, layout<Real>::root_half;
		using layout<Real>::bias, layout<Real>::bias_value, layout<Real>::fraction_mask;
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
		POSIT_NATIVE_INLINE friend numbers sqrt(const numbers& a) noexcept { numbers r; L::sqrt(r, a); return r; }
		POSIT_NATIVE_INLINE friend numbers abs(const numbers& a) noexcept { return select(a < numbers(Real(0)), -a, a); }
		/// NaN if one of the two is
		POSIT_NATIVE_INLINE friend numbers min(const numbers& a, const numbers& b) noexcept { return select(b == b, select(b < a, b, a), b); }
		POSIT_NATIVE_INLINE friend numbers max(const numbers& a, const numbers& b) noexcept { return select(b == b, select(a < b, b, a), b); }

		/// e^x to 1.5 units in the last place. The result is finite and never 0, also where no Real is large or small enough:
		/// a posit made from it is maxpos or minpos then, as it should be
		POSIT_NATIVE_INLINE friend numbers exp(const numbers& x) noexcept {
			constexpr Real reach = Real(L::single ? 87 : 708);
			const power p = natural_power(held(x, -reach, reach));
			return (numbers(Real(1)) + p.rest) * power_of_two(p.k);
		}
		/// tanh(x) to 3 units in the last place
		POSIT_NATIVE_INLINE friend numbers tanh(const numbers& x) noexcept {
			constexpr Real reach = Real(L::single ? 20 : 40);                        // beyond it the result is 1 or -1
			const power p = natural_power(held(x + x, -reach, reach));
			const numbers s = power_of_two(p.k), t = fma(s, p.rest, s - numbers(Real(1)));     // e^2x - 1
			return t / (t + numbers(Real(2)));
		}
		/// The natural logarithm to 2.5 units in the last place. NaN unless x is positive, normal and finite
		POSIT_NATIVE_INLINE friend numbers log(const numbers& x) noexcept {
			numbers e, m;
			L::split(e, m, x);
			const numbers f = m - numbers(Real(1)), s = f / (f + numbers(Real(2))), z = s * s;
			// log(m) = 2 atanh(s)
			numbers q;
			if constexpr (L::single) q = polynomial(z, 0x1.55557ap-1f, 0x1.995ac6p-2f, 0x1.327374p-2f);
			else q = polynomial(z, 0x1.555555555557cp-1, 0x1.99999999845d8p-2, 0x1.2492493fd0d6ap-2, 0x1.c71c529ddc76cp-3, 0x1.74664f28110e1p-3, 0x1.399c6124c0619p-3, 0x1.2f5934d2de78ap-3);
			const numbers small = fma(s * z, q, fma(e, numbers(ln2_low), s + s));
			const mask regular = (numbers(std::numeric_limits<Real>::min()) <= x) & (x <= numbers(std::numeric_limits<Real>::max()));
			return select(regular, fma(e, numbers(ln2_high), small), numbers(std::numeric_limits<Real>::quiet_NaN()));
		}

	private:
		// ln(2) in two parts, the first with so few bits that its product with an exponent is exact
		static constexpr Real ln2_high = L::single ? Real(0x1.62e4p-1f) : Real(0x1.62e42fefa0000p-1);
		static constexpr Real ln2_low  = L::single ? Real(0x1.7f7d1cp-20f) : Real(0x1.cf79abc9e3b3ap-40);

		// c + x (c' + x (c'' + ...
		template<typename... Rest>
		POSIT_NATIVE_INLINE static numbers polynomial(const numbers& x, Real c, Rest... rest) noexcept {
			if constexpr (sizeof...(rest) == 0u) return numbers(c);
			else return fma(polynomial(x, rest...), x, numbers(c));
		}
		// x between two limits, and NaN if it is
		POSIT_NATIVE_INLINE static numbers held(const numbers& x, Real low, Real high) noexcept {
			const numbers a(low), b(high);
			return select(x < a, a, select(b < x, b, x));
		}
		POSIT_NATIVE_INLINE static numbers power_of_two(const numbers& k) noexcept { numbers r; L::power_of_two(r, k); return r; }
		// e^x = 2^k (1 + rest), with the integer k in the lowest bits
		struct power { numbers k, rest; };
		POSIT_NATIVE_INLINE static power natural_power(const numbers& x) noexcept {
			const numbers shift(L::shift), k = fma(x, numbers(Real(1.4426950408889634)), shift), n = k - shift;
			const numbers r = fma(n, numbers(-ln2_low), fma(n, numbers(-ln2_high), x));
			numbers q;
			if constexpr (L::single) q = polynomial(r, 0x1.000000p-1f, 0x1.555556p-3f, 0x1.55549ep-5f, 0x1.11101ep-7f, 0x1.6d8398p-10f, 0x1.a2a3a8p-13f);
			else q = polynomial(r, 0x1.0000000000006p-1, 0x1.5555555555560p-3, 0x1.5555555551a74p-5, 0x1.111111110b665p-7, 0x1.6c16c180f04a6p-10, 0x1.a01a01d37f0a8p-13, 0x1.a019a134e3d5fp-16,
				0x1.71dd8804c3fdbp-19, 0x1.28a80fbd34ac1p-22, 0x1.b0455794b4e5bp-26);
			return { k, fma(r * r, q, r) };
		}
	};

#undef POSIT_LANES_OPERATIONS
#undef POSIT_LANES_TWICE
#undef POSIT_LANES_ONCE
#undef POSIT_LANES_ROUNDED

}}} // namespace sw::universal::posit_approximate
