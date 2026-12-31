#pragma once
// posit_word.hpp: posit arithmetic on an encoding held in one 64-bit word, for nbits <= 32
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// The limb code (posit_limbs.hpp) serves every nbits. For nbits <= 32 a product of two significands
// fits one word, so each operation is a short, nearly branch-free sequence on words. Results are
// bit for bit those of the limb code: rounded once, to nearest, ties to even, never to zero or NaR.
//
// Negative posits are not negated first. An encoding with sign s, regime k, exponent e and fraction f,
// all read from the bits as they stand, has the value
//     (1 + f) * 2^T           for s = 0
//     (f - 2) * 2^(-T - 1)    for s = 1,     with T = k * 2^es + e  and  -T - 1 = ~T
// so a significand is a two's complement number in [1, 2) or [-2, -1), addition and multiplication
// need no sign logic, and rounding acts on the two's complement bit string, which gives the same
// neighbor, and on a tie the same even encoding, as rounding the magnitude.
//
// Every function is constexpr.
#include <bit>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <type_traits>

// POSIT_WORD_ARITHMETIC: 0 keeps every configuration on the limb code
#if !defined(POSIT_WORD_ARITHMETIC)
#define POSIT_WORD_ARITHMETIC 1
#endif

namespace sw { namespace universal { namespace posit_word {

	using word  = std::uint64_t;
	using sword = std::int64_t;

	// the configurations served here. es is bounded so that a scale, and the sum of two, stays far
	// inside a word, and an encoding's exponent field inside the 62 bits below its regime pair
	template<unsigned nbits, unsigned es>
	inline constexpr bool supported = (POSIT_WORD_ARITHMETIC != 0) && nbits >= 2u && nbits <= 32u && es <= 16u;

	template<unsigned nbits> inline constexpr word mask    = ~word(0) >> (64u - nbits);
	template<unsigned nbits> inline constexpr word signbit = word(1) << (nbits - 1u);
	template<unsigned nbits> inline constexpr word nar     = signbit<nbits>;
	template<unsigned nbits> inline constexpr word maxpos  = signbit<nbits> - 1u;

	// the magnitude of the largest scale, that of maxpos and minpos
	template<unsigned nbits, unsigned es> inline constexpr sword max_scale = sword(nbits - 2u) << es;

	// a value m * 2^(scale - 62). Normalized: m in [2^62, 2^63) or [-2^63, -2^62)
	struct number { sword scale; sword m; };

	// zero or NaR, the two encodings without a regime
	template<unsigned nbits>
	constexpr bool special(word u) noexcept { return word(u << (65u - nbits)) == 0u; }

	// the sum's and product's answer when an operand is zero or NaR
	template<unsigned nbits>
	constexpr bool isnar(word u) noexcept { return (u & mask<nbits>) == nar<nbits>; }

	// the normalized value of an encoding that is neither zero nor NaR; bits above nbits are ignored.
	// The significand has at most nbits - 1 bits: the low 33 bits of m are zero for nbits <= 32
	template<unsigned nbits, unsigned es>
	constexpr number decode(word u) noexcept {
		const word  x        = u << (64u - nbits);           // the sign on top
		const sword negative = sword(x) >> 63;               // 0 or -1
		const word  y        = x << 1;                       // the regime on top
		const sword ones     = sword(y) >> 63;               // -1 for a regime of ones
		const int   run      = std::countl_zero(y ^ word(ones));
		const word  rest     = (y << 1) << run;              // exponent and fraction, zeros where cut off
		const sword k        = sword(run - 1) ^ ~ones;       // run - 1 or -run
		if constexpr (es == 0u) {
			return { k ^ negative, sword(((rest >> 2) | (word(1) << 62)) ^ (word(negative) & (word(3) << 62))) };
		}
		else {
			const sword T = (k << es) | sword(rest >> (64u - es));
			const word  f = rest << es;
			return { T ^ negative, sword(((f >> 2) | (word(1) << 62)) ^ (word(negative) & (word(3) << 62))) };
		}
	}

	// the sign and the magnitude, m * 2^(scale - 62) with m in [2^62, 2^63), of an encoding that is neither
	// zero nor NaR, for code that keeps the two apart, such as the quire
	struct magnitude { bool negative; sword scale; word m; };
	template<unsigned nbits, unsigned es>
	constexpr magnitude decode_magnitude(word u) noexcept {
		const word  x        = u << (64u - nbits);
		const word  negative = word(sword(x) >> 63);
		const word  y        = ((x ^ negative) - negative) << 1;       // the magnitude, its regime on top
		const sword ones     = sword(y) >> 63;
		const int   run      = std::countl_zero(y ^ word(ones));
		const word  rest     = (y << 1) << run;
		const sword k        = sword(run - 1) ^ ~ones;
		if constexpr (es == 0u) return { negative != 0u, k, (rest >> 2) | (word(1) << 62) };
		else return { negative != 0u, (k << es) | sword(rest >> (64u - es)), ((rest << es) >> 2) | (word(1) << 62) };
	}

	// the encoding of a normalized value, rounded once. Bits lost below m must have been collected
	// into its lowest bit. The result has zeros above nbits
	template<unsigned nbits, unsigned es>
	constexpr word encode(sword scale, sword m) noexcept {
		const sword negative = m >> 63;
		const sword T        = scale ^ negative;
		const sword k        = T >> es;                      // the regime
		const sword zeros    = k >> 63;                      // -1 for a regime of zeros
		const word  sign     = word(negative) & signbit<nbits>;
		if (word(k + sword(nbits - 2u)) >= word(2u * (nbits - 2u))) [[unlikely]] {
			// the regime fills the encoding: past maxpos or below minpos in magnitude
			return sign | (zeros ? word(1) : maxpos<nbits>);
		}
		// v: the first regime bit and its complement, es exponent bits, and the fraction. Shifting it
		// right arithmetically repeats the regime bit. For nbits <= 32 the low half of v can reach
		// the rounding as sticky bits only, so the fraction bits the exponent pushes out go there
		constexpr word low = (word(1) << es) - 1u;
		word v = (word(m) & (~word(0) >> 2));
		if constexpr (es > 0u) v = (v >> es) | (v & low) | ((word(T) & low) << (62u - es));
		v |= (word(1) << 62) << (zeros + 1);
		const unsigned t = unsigned(k ^ zeros) + (65u - nbits);   // 33 <= t <= 62 for nbits = 32
		word r = word(sword(v) >> t);
		const word rest = v << (64u - t);                    // everything below the encoding, its lowest bit is 0
		r += word(rest + (r & 1u) > (word(1) << 63));
		return (r & maxpos<nbits>) | sign;
	}

	// a nonzero m * 2^(scale - 62), normalized
	constexpr number normalize(sword scale, sword m) noexcept {
		const int n = std::countl_zero(word(m ^ (m >> 63))) - 1;
		return { scale - n, sword(word(m) << n) };
	}

	// a + b
	template<unsigned nbits, unsigned es>
	constexpr word add(word a, word b) noexcept {
		if (special<nbits>(a) || special<nbits>(b)) [[unlikely]] {
			if (isnar<nbits>(a) || isnar<nbits>(b)) return nar<nbits>;
			return (a | b) & mask<nbits>;   // one of them is zero
		}
		const number x = decode<nbits, es>(a);
		const number y = decode<nbits, es>(b);
		const bool swap = x.scale < y.scale;
		const sword scale = swap ? y.scale : x.scale;
		const sword hi    = swap ? y.m : x.m;
		const sword lo    = swap ? x.m : y.m;
		sword d = swap ? y.scale - x.scale : x.scale - y.scale;
		// Halve both for the carry. lo's low 32 bits are then zero: up to d = 32 the shift is exact.
		// Beyond, hi and every rounding boundary next to it are multiples of 2^29, and lo, below
		// 2^29 and never shifted to zero, only shows on which side of hi the sum lies
		if constexpr (2 * max_scale<nbits, es> + 1 > 60) d = (d < 60) ? d : 60;
		const sword sum = (hi >> 1) + ((lo >> 1) >> d);
		if (sum == 0) return 0u;
		const number s = normalize(scale + 1, sum);
		return encode<nbits, es>(s.scale, s.m);
	}

	template<unsigned nbits>
	constexpr word negate(word a) noexcept { return (word(0) - a) & mask<nbits>; }   // zero and NaR stay

	template<unsigned nbits, unsigned es>
	constexpr word sub(word a, word b) noexcept { return add<nbits, es>(a, negate<nbits>(b)); }

	// the exact product, normalized: at most 60 significant bits, so the low bits of m are zero
	constexpr number product(const number& x, const number& y) noexcept {
		// the upper halves hold all bits of both significands
		return normalize(x.scale + y.scale + 2, (x.m >> 32) * (y.m >> 32));
	}

	// a * b
	template<unsigned nbits, unsigned es>
	constexpr word mul(word a, word b) noexcept {
		if (special<nbits>(a) || special<nbits>(b)) [[unlikely]] {
			return (isnar<nbits>(a) || isnar<nbits>(b)) ? nar<nbits> : word(0);
		}
		const number p = product(decode<nbits, es>(a), decode<nbits, es>(b));
		return encode<nbits, es>(p.scale, p.m);
	}

	// a / b; NaR for b = 0
	template<unsigned nbits, unsigned es>
	constexpr word div(word a, word b) noexcept {
		if (special<nbits>(a) || special<nbits>(b)) [[unlikely]] {
			return (isnar<nbits>(a) || special<nbits>(b)) ? nar<nbits> : word(0);
		}
		const number x = decode<nbits, es>(a);
		const number y = decode<nbits, es>(b);
		// magnitudes: n in [2^62, 2^63], d in [2^29, 2^30], so the quotient has 33 bits or more,
		// and its remainder is the sticky bit
		const word n = (x.m < 0) ? word(0) - word(x.m) : word(x.m);
		const word d = ((y.m < 0) ? word(0) - word(y.m) : word(y.m)) >> 33;
		const word q = n / d;
		const sword jammed = sword((q << 1) | word(n - q * d != 0u));
		// n * 2^-62 / (d * 2^-29) = q * 2^-33 = 2q * 2^-34
		const number r = normalize(x.scale - y.scale + 28, ((x.m ^ y.m) < 0) ? -jammed : jammed);
		return encode<nbits, es>(r.scale, r.m);
	}

	// v / 2^d, 0 <= d, with every bit lost collected into the lowest one
	constexpr sword shift_right_jam(sword v, sword d) noexcept {
		if (d >= 63) return (v >> 63) | 1;
		return (v >> d) | sword((word(v) & ((word(1) << d) - 1u)) != 0u);
	}

	// p + c for normalized values, rounded once: p an exact product, c a decoded posit, or both products.
	// Up to a scale difference of 1, where leading bits can cancel, nothing is lost: the lowest two
	// bits of either significand are zero. Beyond, at most one leading bit cancels
	template<unsigned nbits, unsigned es>
	constexpr word sum_of(const number& p, const number& c) noexcept {
		const bool swap = p.scale < c.scale;
		const number& hi = swap ? c : p;
		const number& lo = swap ? p : c;
		const sword sum = (hi.m >> 1) + shift_right_jam(lo.m >> 1, hi.scale - lo.scale);
		if (sum == 0) return 0u;
		const number s = normalize(hi.scale + 1, sum);
		return encode<nbits, es>(s.scale, s.m);
	}

	// a * b + c, rounded once
	template<unsigned nbits, unsigned es>
	constexpr word fma(word a, word b, word c) noexcept {
		if (special<nbits>(a) || special<nbits>(b) || special<nbits>(c)) [[unlikely]] {
			if (isnar<nbits>(a) || isnar<nbits>(b) || isnar<nbits>(c)) return nar<nbits>;
			if (special<nbits>(a) || special<nbits>(b)) return c & mask<nbits>;
			return mul<nbits, es>(a, b);
		}
		return sum_of<nbits, es>(product(decode<nbits, es>(a), decode<nbits, es>(b)), decode<nbits, es>(c));
	}

	// a * b + c * d, rounded once; negate d first for the difference
	template<unsigned nbits, unsigned es>
	constexpr word fmma(word a, word b, word c, word d) noexcept {
		if (special<nbits>(a) || special<nbits>(b)) [[unlikely]] {
			if (isnar<nbits>(a) || isnar<nbits>(b) || isnar<nbits>(c) || isnar<nbits>(d)) return nar<nbits>;
			return mul<nbits, es>(c, d);
		}
		if (special<nbits>(c) || special<nbits>(d)) [[unlikely]] {
			return (isnar<nbits>(c) || isnar<nbits>(d)) ? nar<nbits> : mul<nbits, es>(a, b);
		}
		return sum_of<nbits, es>(product(decode<nbits, es>(a), decode<nbits, es>(b)), product(decode<nbits, es>(c), decode<nbits, es>(d)));
	}

	// a square root to start from: exact when a compiler asks, else the nearest double without its fraction
	constexpr word root_estimate(word n) noexcept {
		if (!std::is_constant_evaluated()) return word(std::sqrt(double(sword(n))));
		word r = 0;
		for (word bit = word(1) << 31; bit != 0u; bit >>= 1) if ((r | bit) * (r | bit) <= n) r |= bit;
		return r;
	}

	// the square root; NaR for a negative a
	template<unsigned nbits, unsigned es>
	constexpr word sqrt(word a) noexcept {
		if (special<nbits>(a)) [[unlikely]] return a & mask<nbits>;
		const number x = decode<nbits, es>(a);
		if (x.m < 0) return nar<nbits>;
		// a = n * 2^(2 e) with n in [2^61, 2^63), so its root is sqrt(n) * 2^e, with 31 or 32 bits before
		// the binary point: one more than any posit here keeps. The remainder is the sticky bit
		const sword odd = x.scale & 1;
		const word n = word(x.m) >> odd;
		const sword e = (x.scale + odd - 62) / 2;
		word r = root_estimate(n);   // the floor of the root, or one more or less
		if (r * r > n) --r;
		else if ((r + 1u) * (r + 1u) <= n) ++r;
		const number s = normalize(e + 61, sword((r << 1) | word(r * r != n)));
		return encode<nbits, es>(s.scale, s.m);
	}

	// the scale of the magnitude, floor(log2(|a|)), of an encoding that is neither zero nor NaR
	template<unsigned nbits, unsigned es>
	constexpr sword scale(word a) noexcept { return decode_magnitude<nbits, es>(a).scale; }

	// the magnitudes of all short posits, m * 2^(scale - fraction bits); m is zero for zero and NaR
	template<unsigned nbits, unsigned es>
	struct factor_table {
		struct factor { std::int16_t scale; std::uint8_t m, negative; };
		static constexpr unsigned fraction = (nbits > es + 3u) ? nbits - 3u - es : 0u;
		static_assert(fraction < 8u && max_scale<nbits, es> < 32768);
		factor of[std::size_t(1) << nbits];
		constexpr factor_table() noexcept : of{} {
			for (word c = 1; c <= mask<nbits>; ++c) {
				if (c == nar<nbits>) continue;
				const magnitude x = decode_magnitude<nbits, es>(c);
				of[c] = { std::int16_t(x.scale), std::uint8_t(x.m >> (62u - fraction)), std::uint8_t(x.negative) };
			}
		}
	};
	template<unsigned nbits, unsigned es> inline constexpr factor_table<nbits, es> factors{};

	// a posit of one configuration, rounded to another
	template<unsigned nbits, unsigned es, unsigned from_nbits, unsigned from_es>
	constexpr word convert(word u) noexcept {
		if (special<from_nbits>(u)) [[unlikely]] return isnar<from_nbits>(u) ? nar<nbits> : word(0);
		const number x = decode<from_nbits, from_es>(u);
		return encode<nbits, es>(x.scale, x.m);
	}

	// whether every value of the configuration is a normal double without rounding
	template<unsigned nbits, unsigned es>
	inline constexpr bool fits_double = supported<nbits, es> && max_scale<nbits, es> <= 1022;

	// the bits of the double equal to a posit that is neither zero nor NaR
	template<unsigned nbits, unsigned es>
	constexpr word double_bits(word u) noexcept {
		static_assert(fits_double<nbits, es>, "a value of this posit configuration is outside the doubles");
		const word  x        = u << (64u - nbits);
		const sword negative = sword(x) >> 63;
		const word  y        = ((x ^ word(negative)) - word(negative)) << 1;   // the magnitude, its regime on top
		const sword ones     = sword(y) >> 63;
		const int   run      = std::countl_zero(y ^ word(ones));
		const word  rest     = (y << 1) << run;
		const sword k        = sword(run - 1) ^ ~ones;
		// exponent bits and fraction bits follow each other in both formats
		return (word(negative) & (word(1) << 63)) | ((word(k) << (52u + es)) + (rest >> (12u - es)) + (word(1023) << 52));
	}

	// the posit nearest to a finite nonzero (-1)^negative * 1.fraction * 2^scale, fraction left-aligned
	template<unsigned nbits, unsigned es>
	constexpr word from_fields(bool negative, sword scale, word fraction) noexcept {
		const word u = encode<nbits, es>(scale, sword((word(1) << 62) | (fraction >> 2) | (fraction & 3u)));
		return negative ? negate<nbits>(u) : u;
	}

}}} // namespace sw::universal::posit_word
