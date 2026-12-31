#pragma once
// posit_native.hpp: posit arithmetic on the doubles of the processor, for nbits <= 32
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// Every posit of up to 32 bits is a double: it has at most 30 significant bits and, for a moderate es, a small
// exponent. So the processor can compute with it. What is left to do is to read an encoding into a double and
// to round a double to an encoding, and both are one table lookup and one or two operations.
//
//   round  Between two powers of two the posits are evenly spaced, by u say. Add (3 * 2^51 + b) u to a double s
//          of this range: the last place of the sum has the weight u, so the processor rounds s to a multiple of u,
//          to nearest, and the lowest bits of the sum count the steps. Consecutive posits have consecutive
//          encodings. Hence, for the right b, these bits are the encoding, and of two neighbors at the same distance
//          the processor takes the even one, as a posit does. Where posits are further apart than powers of two, or
//          beyond minpos and maxpos, other spacings give the right encoding in the same way. The number to add
//          depends on the sign and the exponent of s, its 12 leading bits.
//   read   In such a range the bits of the double are a linear function of the encoding. Its leading bits select the
//          two coefficients. A few blocks of encodings hold several ranges, those of the largest and the smallest
//          posits, together with NaR. They read as NaN, which every operation carries to its end: one test there sends
//          them to the complete decoder.
//
// The results are those of posit_word.hpp and posit_limbs.hpp, bit for bit: rounded once, to nearest, ties to even,
// never to zero or NaR. For nbits <= 27 + es a double is precise enough that rounding to it first does no harm to +, -,
// *, / and the square root: it has two bits more than twice the significant bits of a posit (Figueroa, When is double
// rounding innocuous?, 1995). To + and - it does no harm at all, see sums_round_once(). Beyond, and for fused operations,
// each operation checks for the one harmful case, a double halfway between two posits that is not exact.
//
// Up to 8 bits a whole operation is one lookup: 64 kB hold all results of an addition. The first use of an operation
// fills its table.
//
// This code needs doubles that are evaluated as written, in the rounding mode to nearest. It is not used in constant
// expressions, and not at all where a compiler flag or the processor changes the arithmetic of doubles.
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <universal/number/posit/posit_word.hpp>
#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#endif

// POSIT_NATIVE_ARITHMETIC: 0 keeps every configuration on integer arithmetic
#if !defined(POSIT_NATIVE_ARITHMETIC)
#define POSIT_NATIVE_ARITHMETIC 1
#endif
// POSIT_OPERATION_TABLES: 0 computes with 8 bits as with 16, where 64 kB per operation are too much
#if !defined(POSIT_OPERATION_TABLES)
#define POSIT_OPERATION_TABLES 1
#endif
#if defined(__FAST_MATH__) || defined(_M_FP_FAST) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__) || \
    !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#undef POSIT_NATIVE_ARITHMETIC
#define POSIT_NATIVE_ARITHMETIC 0
#endif

#if defined(__GNUC__) || defined(__clang__)
#define POSIT_NATIVE_INLINE [[gnu::always_inline]] inline
#define POSIT_NATIVE_COLD   [[gnu::noinline, gnu::cold]] inline
#define POSIT_NATIVE_CONSTANT [[gnu::noinline, gnu::const]] inline
#elif defined(_MSC_VER)
#define POSIT_NATIVE_INLINE __forceinline
#define POSIT_NATIVE_COLD   __declspec(noinline) inline
#define POSIT_NATIVE_CONSTANT __declspec(noinline) inline
#else
#define POSIT_NATIVE_INLINE inline
#define POSIT_NATIVE_COLD   inline
#define POSIT_NATIVE_CONSTANT inline
#endif

namespace sw { namespace universal { namespace posit_native {

	using posit_word::word;
	using code = std::uint32_t;      // an encoding, with zeros above nbits

	// the configurations served here. The scale of a product or a quotient stays far from the limits of a double
	template<unsigned nbits, unsigned es>
	inline constexpr bool supported = (POSIT_NATIVE_ARITHMETIC != 0) && posit_word::supported<nbits, es> && nbits >= 3u && posit_word::max_scale<nbits, es> <= 480;

	// whether std::fma is one instruction
#if defined(__FMA__) || defined(__ARM_FEATURE_FMA)
	inline constexpr bool fused_multiply_add = true;
#else
	inline constexpr bool fused_multiply_add = false;
#endif

	// the most significant bits a value has, the hidden bit included
	template<unsigned nbits, unsigned es> inline constexpr int digits = (nbits > es + 3u) ? int(nbits - 2u - es) : 1;

	// whether a double is precise enough for a sum, a quotient or a root that is rounded again, and for a product
	template<unsigned nbits, unsigned es> inline constexpr bool narrow = 2 * digits<nbits, es> + 2 <= 53;

	// A sum of two posits may be rounded to a double first, however many bits they have. Let s be the double nearest to
	// x + y, |x| >= |y|, and e its exponent. The posits nearest to s and to x + y differ only if s is a point t where the
	// nearest posit changes, and x + y = t + d with 0 < |d| <= 2^(e - 53). As t and x have no bits that low, y has them. But t
	// is not a posit, hence not x: they are at least half a gap between posits apart, and y has to bridge that distance.
	// So y has bits from half a gap down to 2^(e - 53), and far from 1 or far from x a posit does not have that many.
	template<unsigned nbits, unsigned es>
	constexpr bool sums_round_once() noexcept {
		constexpr int limit = int(posit_word::max_scale<nbits, es>);
		// the fraction bits of a posit between 2^v and 2^(v + 1), and the logarithm of the number that divides it
		const auto fraction = [](int v) { const int k = v >> es; return int(nbits) - 3 - int(es) - (k ^ (k >> 31)); };
		const auto unit     = [&](int v) { return v - (fraction(v) > 0 ? fraction(v) : 0); };
		for (int e = -limit; e <= limit; ++e) {
			const int half = e - (fraction(e) >= 0 ? fraction(e) + 1 : 0);        // 2^half divides t
			for (int x = e - 1; x <= e + 1; ++x) {                                 // the exponent of x: beyond, s is exact (Sterbenz)
				if (x < -limit || x > limit) continue;
				const int gap      = (half < unit(x)) ? half : unit(x);        // |t - x| >= 2^gap, so |y| > 2^(gap - 1)
				const int smallest = (gap - 1 > -limit) ? gap - 1 : -limit;    // larger ones are divided by larger numbers
				if (unit(smallest) <= e - 53) return false;
			}
		}
		return true;
	}

	template<unsigned nbits> inline constexpr code mask = code(posit_word::mask<nbits>);
	template<unsigned nbits> inline constexpr code nar  = code(posit_word::nar<nbits>);

	inline constexpr word quiet_nan = word(0x7FF8) << 48;

	/////////////////////////////////////////////////////////////////////////////////
	// from a double to an encoding

	// The number to add to a native one, by the sign and the exponent of that, which are its leading bits. Where no number is
	// large enough, all of a binade have one encoding. Then this is a NaN that carries it, and so is the sum: the code for
	// single numbers asks for NaN and goes another way, and that for vectors takes the encoding. Infinities and NaN have NaR.
	// Zero and the numbers below the normal ones share an entry, which is for zero, or with tiny for those numbers
	template<unsigned nbits, unsigned es, typename Real = double, bool tiny = false>
	struct rounding_table {
		using Bits = std::conditional_t<sizeof(Real) == 4u, std::uint32_t, std::uint64_t>;
		static constexpr int mantissa = std::numeric_limits<Real>::digits - 1, bias = std::numeric_limits<Real>::max_exponent - 1;
		static constexpr int binades  = 2 * (bias + 1);
		alignas(64) Real addend[2 * binades];

		constexpr rounding_table() noexcept : addend{} {
			constexpr int  limit = int(posit_word::max_scale<nbits, es>);
			constexpr word one   = word(1) << 62;
			for (int exponent = 0; exponent < binades; ++exponent) {
				const int e = exponent - bias;
				word first = 0;       // the encoding that a sum with the mantissa 1.5 stands for
				int  unit  = e + 2;   // the logarithm of the spacing: with this one, every number of the binade rounds to 0 steps
				if (exponent == binades - 1) first = posit_word::nar<nbits>;
				else if (e >= limit) first = posit_word::maxpos<nbits>;
				else if (e < -limit) first = (exponent == 0 && !tiny) ? 0u : 1u;
				else {
					const word at = posit_word::encode<nbits, es>(e, posit_word::sword(one));
					const int  k  = e >> es;
					const int  f  = int(nbits) - 3 - int(es) - (k ^ (k >> 31));   // the fraction bits
					if (f >= 0) {
						unit  = e - f;
						first = at - (word(1) << f);
					}
					else {
						// posits are powers of two, further apart: either one encoding for the whole binade, or 2^e is
						// halfway between two of them
						const word above = posit_word::encode<nbits, es>(e, posit_word::sword(one + 1u));
						const word below = posit_word::encode<nbits, es>(e - 1, posit_word::sword(one + (one - 1u)));
						if (above != below) unit = e + 1;
						first = below;
					}
				}
				const bool finite = unit + mantissa <= bias;
				const Bits start  = finite ? Bits((Bits(unit + mantissa + bias) << mantissa) + (Bits(1) << (mantissa - 1)))
				                           : std::bit_cast<Bits>(std::numeric_limits<Real>::quiet_NaN());
				addend[exponent]           = std::bit_cast<Real>(Bits(start + first));
				addend[exponent + binades] = std::bit_cast<Real>(Bits(finite ? start - first : start + ((word(0) - first) & posit_word::mask<nbits>)));
			}
		}
	};
	template<unsigned nbits, unsigned es, typename Real = double, bool tiny = false>
	inline constexpr rounding_table<nbits, es, Real, tiny> rounding{};

	POSIT_NATIVE_INLINE double addend_of(const double* table, double s) noexcept { return table[std::bit_cast<word>(s) >> 52]; }

	// the encoding in the lowest bits of a sum with an addend; bits above nbits are not zero for a negative number
	POSIT_NATIVE_INLINE code low_bits(double t) noexcept { return code(std::bit_cast<word>(t)); }

	// a double, rounded to nearest. The sum of table and s is NaN for infinities, NaN and numbers above 2^969
	template<unsigned nbits, unsigned es>
	POSIT_NATIVE_INLINE double rounded(double s) noexcept { return s + addend_of(rounding<nbits, es>.addend, s); }

	/////////////////////////////////////////////////////////////////////////////////
	// from an encoding to a double

	// a block is an encoding whose lower bits are zero, and those before it, down to the previous such one: so
	// zero is alone in its block
	inline constexpr unsigned index_bits = 9u;

	template<unsigned nbits> inline constexpr bool small = nbits <= index_bits + 1u;   // all values fit a table

	template<unsigned nbits, unsigned es, bool all = small<nbits>>
	struct reading_table {
		static constexpr unsigned low = nbits - index_bits;
		word step[(1u << index_bits) + 1u];
		word base[(1u << index_bits) + 1u];     // the bits of the double are step * encoding + base

		constexpr reading_table() noexcept : step{}, base{} {
			constexpr word length = word(1) << low;
			for (word block = 1; block <= (word(1) << index_bits); ++block) {
				const word last = block << low, first = last - length + 1u;
				step[block] = 0;
				base[block] = quiet_nan;
				if (last > posit_word::mask<nbits> || last == posit_word::nar<nbits>) continue;
				// linear, if the first step leads to the last encoding: steps shrink towards 1, or grow away from it
				const word from = posit_word::double_bits<nbits, es>(first);
				const word next = posit_word::double_bits<nbits, es>(first + 1u) - from;
				if (posit_word::double_bits<nbits, es>(last) - from != next * (length - 1u)) continue;
				step[block] = next;
				base[block] = from - next * first;
			}
		}
	};
	template<unsigned nbits, unsigned es>
	struct reading_table<nbits, es, true> {
		double value[std::size_t(1) << nbits];
		constexpr reading_table() noexcept : value{} {
			for (word c = 1; c <= posit_word::mask<nbits>; ++c)
				value[c] = std::bit_cast<double>(posit_word::isnar<nbits>(c) ? quiet_nan : posit_word::double_bits<nbits, es>(c));
		}
	};
	template<unsigned nbits, unsigned es> inline constexpr reading_table<nbits, es> reading{};

	// the value of an encoding, or NaN for NaR and for those that need value()
	template<unsigned nbits, unsigned es>
	POSIT_NATIVE_INLINE double read(code c) noexcept {
		const auto& table = reading<nbits, es>;
		if constexpr (small<nbits>) return table.value[c];
		else {
			const word x = c, block = (x + ((word(1) << table.low) - 1u)) >> table.low;
			return std::bit_cast<double>(x * table.step[block] + table.base[block]);
		}
	}

	// the value of any encoding, NaN for NaR
	template<unsigned nbits, unsigned es>
	POSIT_NATIVE_INLINE double value(code c) noexcept {
		if (posit_word::special<nbits>(c)) return (c == 0u) ? 0.0 : std::bit_cast<double>(quiet_nan);
		return std::bit_cast<double>(posit_word::double_bits<nbits, es>(c));
	}

	/////////////////////////////////////////////////////////////////////////////////
	// arithmetic

	// the root of a number that is not negative; NaN otherwise
	POSIT_NATIVE_INLINE double root(double x) noexcept {
#if defined(__SSE2__) || defined(_M_X64)
		return _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(x)));   // std::sqrt would set errno
#else
		return std::sqrt(x);
#endif
	}

	// what a + b loses in s, its double: exact (Knuth)
	POSIT_NATIVE_INLINE double sum_error(double a, double b, double s) noexcept {
		const double z = s - a;
		return (a - (s - z)) + (b - z);
	}

	// s for a number s + error that is not a double, with the error left in the last bit of s: rounded to odd
	POSIT_NATIVE_INLINE double jammed(double s, double error) noexcept {
		const word bits = std::bit_cast<word>(s);
		if (error == 0.0 || (bits & 1u) != 0u) return s;
		return std::bit_cast<double>(((error > 0.0) == (s > 0.0)) ? bits + 1u : bits - 1u);
	}

	// a quotient and a root, with what they lost left in the last bit: their remainders are doubles
	POSIT_NATIVE_INLINE double jammed_quotient(double x, double y) noexcept {
		const double s = x / y;
		if (!(std::fabs(s) <= DBL_MAX)) return std::bit_cast<double>(quiet_nan);
		const double rest = std::fma(-s, y, x);
		return jammed(s, (y < 0.0) ? -rest : rest);
	}
	POSIT_NATIVE_INLINE double jammed_root(double x) noexcept {
		const double s = root(x);
		return jammed(s, std::fma(-s, s, x));
	}

	// half the spacing at an addend: 2^52 steps are the power of two below it
	POSIT_NATIVE_INLINE double half_step(double addend) noexcept {
#if defined(__SSE2__) || defined(_M_X64)
		return _mm_cvtsd_f64(_mm_and_pd(_mm_set_sd(addend), _mm_castsi128_pd(_mm_set1_epi64x(std::int64_t(word(0xFFF) << 52))))) * 0x1p-53;
#else
		return std::bit_cast<double>(std::bit_cast<word>(addend) & (word(0xFFF) << 52)) * 0x1p-53;
#endif
	}

	// the encoding in a sum with an addend that is not NaN
	template<unsigned nbits>
	POSIT_NATIVE_INLINE code encoding_in(double t) noexcept { return low_bits(t) & mask<nbits>; }

	// Whether all numbers off from a sum s of doubles by at most the unit roundoff times m round to one posit, and its encoding.
	// False for a NaN
	template<unsigned nbits, unsigned es>
	POSIT_NATIVE_INLINE bool settled(double s, double m, code& result) noexcept {
		const double e = m * (0x1p-53 * 1.0001);                            // the factor is for the roundings in m
		const double addend = addend_of(rounding<nbits, es>.addend, s), t = s + addend, half = half_step(addend);
		result = encoding_in<nbits>(t);
		// The next number halfway between two posits is half a step less |s - (t - addend)| away from s where posits are evenly
		// spaced. Below a power of two steps may be shorter, by a factor of up to 8: there the second condition is enough
		return (std::fabs(s - (t - addend)) + e < half && 8.0 * e < half) || (e == 0.0 && t == t);
	}

	// a double rounded to a posit, NaR for infinities and NaN: for the results of arithmetic, which are neither
	// subnormal nor above 2^969
	template<unsigned nbits, unsigned es>
	POSIT_NATIVE_INLINE code encode(double s) noexcept {
		const double t = rounded<nbits, es>(s);
		return (t != t) ? nar<nbits> : encoding_in<nbits>(t);
	}

	enum class operation { add, sub, mul, div };

	// any operands
	template<operation op, unsigned nbits, unsigned es>
	POSIT_NATIVE_COLD code complete(code a, code b) noexcept {
		if constexpr (narrow<nbits, es> || op == operation::add || op == operation::sub || (op == operation::div && fused_multiply_add)) {
			const double x = value<nbits, es>(a);
			const double y = (op == operation::sub) ? -value<nbits, es>(b) : value<nbits, es>(b);
			double s;
			if constexpr (op == operation::mul) s = x * y;
			else if constexpr (op == operation::div) s = narrow<nbits, es> ? x / y : jammed_quotient(x, y);
			else s = x + y;
			return encode<nbits, es>(s);
		}
		else if constexpr (op == operation::mul) return code(posit_word::mul<nbits, es>(a, b));
		else return code(posit_word::div<nbits, es>(a, b));
	}

	template<operation op, unsigned nbits, unsigned es>
	POSIT_NATIVE_INLINE code compute(code a, code b) noexcept {
		const double x = read<nbits, es>(a);
		const double y = (op == operation::sub) ? -read<nbits, es>(b) : read<nbits, es>(b);
		double s;
		if constexpr (op == operation::mul) s = x * y;
		else if constexpr (op == operation::div) s = x / y;
		else s = x + y;
		const double addend = addend_of(rounding<nbits, es>.addend, s);
		double t = s + addend;
		if constexpr (narrow<nbits, es> || op == operation::add || op == operation::sub) {
			static_assert(narrow<nbits, es> || sums_round_once<nbits, es>());
			if (t != t) [[unlikely]] return complete<op, nbits, es>(a, b);
		}
		else if constexpr (op == operation::mul && fused_multiply_add) {
			t = std::fma(x, y, addend);      // the exact product, rounded once
			if (t != t) [[unlikely]] return complete<op, nbits, es>(a, b);
		}
		else {
			if (!(std::fabs(s - (t - addend)) < half_step(addend))) [[unlikely]] return complete<op, nbits, es>(a, b);
		}
		return encoding_in<nbits>(t);
	}

	// all results of an operation
	template<unsigned nbits> inline constexpr bool tabulated = (POSIT_OPERATION_TABLES != 0) && nbits <= 8u;

	template<operation op, unsigned nbits, unsigned es>
	struct operation_table {
		alignas(64) std::uint8_t result[std::size_t(1) << (2u * nbits)];
		operation_table() noexcept {
			for (code i = 0; i < (code(1) << (2u * nbits)); ++i) result[i] = std::uint8_t(compute<op, nbits, es>(i >> nbits, i & mask<nbits>));
		}
	};
	// The same pointer, of which the compiler knows nothing
	template<typename T>
	POSIT_NATIVE_INLINE const T* hidden(const T* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
		__asm__("" : "+r"(p));
#endif
		return p;
	}
	// The table, filled by the first call. Every call returns the same address, so a compiler asks once per function
	// or loop and not once per operation: a test at every operation took a third of the time. It must not find out which
	// address that is: clang with link-time optimization then uses it without the call, and nobody fills the table
	template<operation op, unsigned nbits, unsigned es>
	POSIT_NATIVE_CONSTANT const std::uint8_t* results() noexcept {
		static const operation_table<op, nbits, es> table;
		return hidden(table.result);
	}

	template<operation op, unsigned nbits, unsigned es>
	POSIT_NATIVE_INLINE code result_of(code a, code b) noexcept {
		if constexpr (tabulated<nbits> && op == operation::sub) return result_of<operation::add, nbits, es>(a, (0u - b) & mask<nbits>);
		else if constexpr (tabulated<nbits>) {
			return results<op, nbits, es>()[(std::size_t(a) << nbits) | b];
		}
		else return compute<op, nbits, es>(a, b);
	}

	template<unsigned nbits, unsigned es> POSIT_NATIVE_INLINE code add(code a, code b) noexcept { return result_of<operation::add, nbits, es>(a, b); }
	template<unsigned nbits, unsigned es> POSIT_NATIVE_INLINE code sub(code a, code b) noexcept { return result_of<operation::sub, nbits, es>(a, b); }
	template<unsigned nbits, unsigned es> POSIT_NATIVE_INLINE code mul(code a, code b) noexcept { return result_of<operation::mul, nbits, es>(a, b); }
	template<unsigned nbits, unsigned es> POSIT_NATIVE_INLINE code div(code a, code b) noexcept { return result_of<operation::div, nbits, es>(a, b); }

	// the square root
	template<unsigned nbits, unsigned es>
	POSIT_NATIVE_COLD code complete_sqrt(code a) noexcept {
		if constexpr (narrow<nbits, es>) return encode<nbits, es>(root(value<nbits, es>(a)));
		else if constexpr (fused_multiply_add) return encode<nbits, es>(jammed_root(value<nbits, es>(a)));
		else return code(posit_word::sqrt<nbits, es>(a));
	}
	template<unsigned nbits, unsigned es>
	struct root_table {
		std::uint8_t result[std::size_t(1) << nbits];
		constexpr root_table() noexcept : result{} {
			for (word c = 0; c <= posit_word::mask<nbits>; ++c) result[c] = std::uint8_t(posit_word::sqrt<nbits, es>(c));
		}
	};
	template<unsigned nbits, unsigned es> inline constexpr root_table<nbits, es> roots{};

	template<unsigned nbits, unsigned es>
	POSIT_NATIVE_INLINE code sqrt(code a) noexcept {
		if constexpr (tabulated<nbits>) return roots<nbits, es>.result[a];
		const double s = root(read<nbits, es>(a));
		const double addend = addend_of(rounding<nbits, es>.addend, s);
		const double t = s + addend;
		if constexpr (narrow<nbits, es>) {
			if (t != t) [[unlikely]] return complete_sqrt<nbits, es>(a);
		}
		else if (!(std::fabs(s - (t - addend)) < half_step(addend))) [[unlikely]] return complete_sqrt<nbits, es>(a);
		return encoding_in<nbits>(t);
	}

	// whether fused operations are served: where a product of two values is a double, or its error is one operation away
	template<unsigned nbits, unsigned es>
	inline constexpr bool fused = supported<nbits, es> && (narrow<nbits, es> || fused_multiply_add);

	// whether a sum of two products of posits is a double: all are multiples of minpos^2, and at most 2 maxpos^2
	template<unsigned nbits, unsigned es>
	inline constexpr bool sums_are_exact = 4 * posit_word::max_scale<nbits, es> + 1 <= DBL_MANT_DIG;

	// The sum of a product p of two posits and a posit q, both of them doubles, may be rounded to a double s first, with one
	// exception: s = p, and p is halfway between two posits, where q decides. For let s be a point t where the nearest posit
	// changes, neither p nor q, and p + q = t + d with 0 < |d| <= 2^(e - 53), e the exponent of s. A posit has at most
	// f = digits - 1 fraction bits, a product 2 f + 1. So t and the larger of p and q are multiples of 2^(e - 2 - 2 f) and at
	// least that far apart, the smaller one is more than half of that and has bits as low as those of d: at least 50 - 2 f
	// fraction bits. That is more than f for f <= 16. A second product may have 2 f + 1
	template<unsigned nbits, unsigned es>
	inline constexpr bool only_absorbed_terms_matter = digits<nbits, es> <= 17;

	// p + q rounded once, for products p and q or a posit q, as the sum with an addend. NaN where that takes care
	template<unsigned nbits, unsigned es, unsigned factors>   // of q
	POSIT_NATIVE_INLINE double fused_sum(double p, double q) noexcept {
		const double s      = p + q;
		const double addend = addend_of(rounding<nbits, es>.addend, s);
		const double t      = s + addend;
		if constexpr (sums_are_exact<nbits, es>) return t;
		else {
			bool good;
			if constexpr (factors == 1u && only_absorbed_terms_matter<nbits, es>) good = (s != p) | (q == 0.0);
			else good = std::fabs(s - (t - addend)) < half_step(addend);
			return good ? t : std::bit_cast<double>(quiet_nan);
		}
	}

	// a * b + c, rounded once
	template<unsigned nbits, unsigned es>
	POSIT_NATIVE_COLD code complete_fma(code a, code b, code c) noexcept {
		if constexpr (narrow<nbits, es>) {
			const double p = value<nbits, es>(a) * value<nbits, es>(b), q = value<nbits, es>(c), s = p + q;
			return encode<nbits, es>(jammed(s, sum_error(p, q, s)));
		}
		else return code(posit_word::fma<nbits, es>(a, b, c));
	}
	template<unsigned nbits, unsigned es>
	POSIT_NATIVE_INLINE code fma(code a, code b, code c) noexcept {
		const double x = read<nbits, es>(a), y = read<nbits, es>(b), z = read<nbits, es>(c);
		double t;
		if constexpr (narrow<nbits, es>) {
			t = fused_sum<nbits, es, 1u>(x * y, z);
			if (t != t) [[unlikely]] return complete_fma<nbits, es>(a, b, c);
		}
		else {
			const double s = std::fma(x, y, z);      // rounded once, and wrong only halfway between two posits
			const double addend = addend_of(rounding<nbits, es>.addend, s);
			t = s + addend;
			if (!(std::fabs(s - (t - addend)) < half_step(addend))) [[unlikely]] return complete_fma<nbits, es>(a, b, c);
		}
		return encoding_in<nbits>(t);
	}

	// a * b + c * d, rounded once
	template<unsigned nbits, unsigned es>
	POSIT_NATIVE_COLD code complete_fmma(code a, code b, code c, code d) noexcept {
		if constexpr (narrow<nbits, es>) {
			const double p = value<nbits, es>(a) * value<nbits, es>(b), q = value<nbits, es>(c) * value<nbits, es>(d), s = p + q;
			return encode<nbits, es>(jammed(s, sum_error(p, q, s)));
		}
		else return code(posit_word::fmma<nbits, es>(a, b, c, d));
	}
	template<unsigned nbits, unsigned es>
	POSIT_NATIVE_INLINE code fmma(code a, code b, code c, code d) noexcept {
		if constexpr (narrow<nbits, es>) {
			const double p = read<nbits, es>(a) * read<nbits, es>(b), q = read<nbits, es>(c) * read<nbits, es>(d);
			const double t = fused_sum<nbits, es, 2u>(p, q);
			if (t != t) [[unlikely]] return complete_fmma<nbits, es>(a, b, c, d);
			return encoding_in<nbits>(t);
		}
		else {      // the second product is rounded, and then the sum
			const double q = read<nbits, es>(c) * read<nbits, es>(d), s = std::fma(read<nbits, es>(a), read<nbits, es>(b), q);
			code r;
			if (!settled<nbits, es>(s, std::fabs(s) + std::fabs(q), r)) [[unlikely]] return complete_fmma<nbits, es>(a, b, c, d);
			return r;
		}
	}

	/////////////////////////////////////////////////////////////////////////////////
	// conversions

	// an encoding as a double, NaN for NaR: exact
	template<unsigned nbits, unsigned es>
	POSIT_NATIVE_COLD double complete_value(code a) noexcept { return value<nbits, es>(a); }
	template<unsigned nbits, unsigned es>
	POSIT_NATIVE_INLINE double to_double(code a) noexcept {
		const double x = read<nbits, es>(a);
		if constexpr (!small<nbits>) {
			if (x != x) [[unlikely]] return complete_value<nbits, es>(a);
		}
		return x;
	}

	// whether an integer is a double for certain
	template<typename Integer>
	constexpr bool is_double(Integer n) noexcept {
		if constexpr (sizeof(Integer) <= 4u) return true;
		else if constexpr (std::is_signed_v<Integer>) return word(n) + (word(1) << 53) <= (word(1) << 54);
		else return n <= (word(1) << 53);
	}

	// any double, rounded to nearest: NaR for infinities and NaN, never zero for a number that is not
	template<unsigned nbits, unsigned es>
	POSIT_NATIVE_COLD code complete_from_double(double x) noexcept {
		if (x != x || std::fabs(x) > DBL_MAX) return nar<nbits>;
		const code magnitude = (std::fabs(x) < 1.0) ? code(1) : code(posit_word::maxpos<nbits>);
		return (x < 0.0) ? (code(0) - magnitude) & mask<nbits> : magnitude;
	}
	template<unsigned nbits, unsigned es>
	POSIT_NATIVE_INLINE code from_double(double x) noexcept {
		const double t = rounded<nbits, es>(x);
		const bool subnormal = (std::bit_cast<word>(x) << 1) - 1u < (word(1) << 53) - 1u;
		if (t != t || subnormal) [[unlikely]] return complete_from_double<nbits, es>(x);
		return encoding_in<nbits>(t);
	}

	// a posit of one configuration, rounded to another
	template<unsigned nbits, unsigned es, unsigned from_nbits, unsigned from_es>
	POSIT_NATIVE_COLD code complete_convert(code a) noexcept { return encode<nbits, es>(value<from_nbits, from_es>(a)); }
	template<unsigned nbits, unsigned es, unsigned from_nbits, unsigned from_es>
	POSIT_NATIVE_INLINE code convert(code a) noexcept {
		const double t = rounded<nbits, es>(read<from_nbits, from_es>(a));
		if (t != t) [[unlikely]] return complete_convert<nbits, es, from_nbits, from_es>(a);
		return encoding_in<nbits>(t);
	}

}}} // namespace sw::universal::posit_native
