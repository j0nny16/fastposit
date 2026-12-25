#pragma once
// scalar_sums.hpp: sums of products of posits on the doubles of the processor, rounded once
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// The scalar counterpart of products.hpp, for few terms and for terms that are not neighbors in memory. It needs no
// particular processor. fdp.hpp uses it for all its sums, so that a quire is the exception:
//
//   1. s, the sum in doubles. Every addition is off by at most u times its own result, u the unit roundoff, so the sum of
//      the magnitudes of all partial sums, times u, is a bound for the error. When all numbers that close to s round
//      to the same posit, that is the result.
//   2. Where a product of two posits is a double, for nbits <= 16 mostly, a sum with the errors of all its additions
//      is exact with few exceptions, and rounds a tie as a tie.
//   3. The rest is for the caller's quire.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <universal/number/posit/posit_native.hpp>

namespace sw { namespace universal { namespace posit_sums {

	using posit_native::code;

	template<unsigned nbits, unsigned es>
	inline constexpr bool supported = posit_native::supported<nbits, es>;

	// how many products of any two posits a double sums without rounding: they are multiples of minpos^2, and at most maxpos^2
	template<unsigned nbits, unsigned es>
	constexpr std::size_t exact_terms() noexcept {
		constexpr int bits = 53 - 4 * int(posit_word::max_scale<nbits, es>);
		return bits < 0 ? 0u : std::size_t(1) << (bits < 31 ? bits : 31);
	}

	/////////////////////////////////////////////////////////////////////////////////
	// terms

	// A line of posits: at(i) is the encoding of number i. read() is NaN for NaR and for a few encodings that need value()
	template<unsigned nbits, unsigned es, typename At>
	struct line {
		At at;
		POSIT_NATIVE_INLINE double read(std::size_t i) const noexcept { return posit_native::read<nbits, es>(at(i)); }
		POSIT_NATIVE_INLINE double value(std::size_t i) const noexcept { return posit_native::value<nbits, es>(at(i)); }
	};
	template<unsigned nbits, unsigned es, typename At>
	POSIT_NATIVE_INLINE line<nbits, es, At> line_of(At at) noexcept { return { at }; }

	// the second factors of a sum of posits
	struct ones {
		static constexpr double read(std::size_t) noexcept { return 1.0; }
		static constexpr double value(std::size_t) noexcept { return 1.0; }
	};

	/////////////////////////////////////////////////////////////////////////////////
	// a sum with the errors of its additions

	// hi + lo, off from the exact sum by at most error
	struct expansion { double hi, lo, error; };

	// s += x, and the rounding error, exactly
	POSIT_NATIVE_INLINE double add_exactly(double& s, double x) noexcept {
		const double t = s + x, e = posit_native::sum_error(s, x, t);
		s = t;
		return e;
	}
	POSIT_NATIVE_INLINE void add(expansion& sum, double x) noexcept { sum.error += std::fabs(add_exactly(sum.lo, add_exactly(sum.hi, x))); }

	// x + y rounded to odd: a later rounding to fewer bits then rounds the exact sum
	POSIT_NATIVE_INLINE double add_to_odd(double x, double y) noexcept {
		const double e = add_exactly(x, y);
		return posit_native::jammed(x, e);
	}

	// the encoding that every number of the expansion's interval rounds to; false when there are two, or a NaN
	template<unsigned nbits, unsigned es>
	inline bool settle(const expansion& x, code& result) noexcept {
		if (!(std::fabs(x.hi) + std::fabs(x.lo) + x.error < 1.0e300)) return false;
		const auto round = [](double hi, double lo) { return posit_native::from_double<nbits, es>(add_to_odd(hi, lo)); };
		result = round(x.hi, x.lo);
		if (x.error == 0.0) return true;
		// the additions that formed error, and those below, round: widen by more than they lose
		const double reach = x.error * 1.0625 + std::fabs(x.lo) * 4.0e-16;
		return round(x.hi, x.lo - reach) == round(x.hi, x.lo + reach);
	}

	/////////////////////////////////////////////////////////////////////////////////
	// the sum

	// a native sum, and the magnitudes of all its partial sums that may be rounded, as far as they are needed
	template<unsigned nbits, unsigned es, bool exact>
	struct native_sum {
		double s, m;

		template<typename A, typename B>
		POSIT_NATIVE_INLINE native_sum(const A& a, const B& b, std::size_t i) noexcept : s(a.read(i) * b.read(i)), m(0.0) {
			if constexpr (!posit_native::narrow<nbits, es>) m = std::fabs(s);
		}
		template<typename A, typename B>
		POSIT_NATIVE_INLINE void add(const A& a, const B& b, std::size_t i) noexcept {
			const double x = a.read(i), y = b.read(i);
			if constexpr (posit_native::narrow<nbits, es>) s += x * y;     // fused or not: the product is a double
			else if constexpr (posit_native::fused_multiply_add) s = std::fma(x, y, s);
			else { const double p = x * y; s += p; m += std::fabs(p); }
			if constexpr (!exact) m += std::fabs(s);
		}
		POSIT_NATIVE_INLINE void add(const native_sum& other) noexcept {
			s += other.s;
			if constexpr (!exact) m += other.m + std::fabs(s);
		}
	};

	template<unsigned nbits, unsigned es, bool exact, typename A, typename B>
	POSIT_NATIVE_INLINE native_sum<nbits, es, exact> sum_natively(std::size_t n, const A& a, const B& b) noexcept {
		using Sum = native_sum<nbits, es, exact>;
		Sum sum(a, b, 0u);
		std::size_t i = 1u;
		if (n >= 8u) {
			// an addition takes several cycles, and four at a time do not wait for each other
			Sum s1(a, b, 1u), s2(a, b, 2u), s3(a, b, 3u);
			for (i = 4u; i + 4u <= n; i += 4u) { sum.add(a, b, i); s1.add(a, b, i + 1u); s2.add(a, b, i + 2u); s3.add(a, b, i + 3u); }
			sum.add(s1);
			s2.add(s3);
			sum.add(s2);
		}
		for (; i < n; ++i) sum.add(a, b, i);
		return sum;
	}

	// The same for any operands. As in a quire, 0 times NaR is 0
	template<unsigned nbits, unsigned es, typename A, typename B>
	POSIT_NATIVE_COLD bool sum_carefully(std::size_t n, const A& a, const B& b, code& result) noexcept {
		expansion sum{ 0.0, 0.0, 0.0 };
		for (std::size_t i = 0; i < n; ++i) {
			const double x = a.value(i), y = b.value(i);
			if (x == 0.0 || y == 0.0) continue;
			if (x != x || y != y) { result = posit_native::nar<nbits>; return true; }
			if constexpr (posit_native::narrow<nbits, es>) add(sum, x * y);
		}
		if constexpr (posit_native::narrow<nbits, es>) return settle<nbits, es>(sum, result);
		else return false;
	}

	/// result = the sum of a(i) b(i) over i < n, rounded once. False when only a quire can tell
	template<unsigned nbits, unsigned es, typename A, typename B>
	POSIT_NATIVE_INLINE bool sum_of_products(std::size_t n, const A& a, const B& b, code& result) noexcept {
		using namespace posit_native;
		if (n == 0u) { result = 0u; return true; }
		if (n <= exact_terms<nbits, es>()) {
			const double t = rounded<nbits, es>(sum_natively<nbits, es, true>(n, a, b).s);
			result = encoding_in<nbits>(t);
			if (t == t) [[likely]] return true;
		}
		else if constexpr (exact_terms<nbits, es>() < (std::size_t(1) << 31)) {
			const native_sum<nbits, es, false> sum = sum_natively<nbits, es, false>(n, a, b);
			const double e = sum.m * (0x1p-53 * 1.0001);                    // the factor is for the roundings in m
			const double addend = addend_of(rounding<nbits, es>.addend, sum.s), t = sum.s + addend, half = half_step(addend);
			result = encoding_in<nbits>(t);
			// The next number halfway between two posits is half a step less |s - (t - addend)| away from s where posits are evenly
			// spaced. Below a power of two steps may be shorter, by a factor of up to 8: there the second condition is enough
			if ((std::fabs(sum.s - (t - addend)) + e < half && e < 0.125 * half) || (e == 0.0 && t == t)) [[likely]] return true;
		}
		return sum_carefully<nbits, es>(n, a, b, result);
	}

}}} // namespace sw::universal::posit_sums
