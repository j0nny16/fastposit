#pragma once
// pow.hpp: power functions for posits
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// Correctly rounded at every nbits (#1855): computed by efloat's correctly rounded pow and rounded once
// into the posit by posit_limbs::evaluate, which applies Ziv's test on the posit side, so the posit's
// whole precision and range hold. For nbits <= 32 a double answers first, where it can decide.
//
// The special cases are IEEE-754's (pow(x, 0) = 1, pow(1, y) = 1, pow(0, y > 0) = 0), with NaR for
// NaN: pow(0, y < 0) is a pole and a negative x to a non-integer y has no real value, both NaR, as is
// a NaR operand. A nonzero x has a nonzero power, so past the posit's range the result saturates at
// +-maxpos and +-minpos.
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <universal/number/posit/math/evaluate.hpp>

namespace sw { namespace universal {

	namespace posit_limbs {

		// x^y if that is an odd integer below 2^53 times a power of two, and 0 otherwise. No other result is a tie
		// between two posits. x has at most 53 significant bits and is not 0
		inline double exact_power(double x, double y) noexcept {
			if (!(std::fabs(y) < 1100.0) || !(std::fabs(x) <= DBL_MAX)) return 0.0;
			// |x| = m 2^e with an odd integer m
			int e;
			std::uint64_t m = static_cast<std::uint64_t>(std::ldexp(std::frexp(std::fabs(x), &e), 53));
			e += std::countr_zero(m) - 53;
			m >>= std::countr_zero(m);
			// y with a fraction: only a square has a root that ends
			const bool negative = x < 0.0;
			if (negative && y != std::trunc(y)) return 0.0;
			while (y != std::trunc(y)) {
				const std::uint64_t root = static_cast<std::uint64_t>(std::sqrt(static_cast<double>(m)) + 0.5);
				if (root * root != m || (e & 1) != 0) return 0.0;
				m = root;
				e /= 2;
				y *= 2.0;
				if (!(std::fabs(y) < 1100.0)) return 0.0;
			}
			const int n = static_cast<int>(y);
			std::uint64_t power = 1;
			if (m != 1u) {
				if (n < 0) return 0.0;
				for (int i = 0; i < n; ++i) {
					if (power > (std::uint64_t(1) << 53) / m) return 0.0;
					power *= m;
				}
			}
			if (e * n > 1000 || e * n < -1000) return 0.0;
			return std::ldexp(static_cast<double>(power), e * n) * ((negative && (n & 1) != 0) ? -1.0 : 1.0);
		}

		// x^y where neither is NaR or NaN. y is a double, and exponent(W) the same number for efloat
		template<unsigned nbits, unsigned es, typename bt, typename Exponent>
		inline posit<nbits, es, bt> power(posit<nbits, es, bt> x, double y, Exponent&& exponent) {
			using Posit = posit<nbits, es, bt>;
			if constexpr (exact_doubles<nbits, es>) {
				const double exact = x.iszero() ? 0.0 : exact_power(static_cast<double>(x), y);
				if (exact != 0.0) return Posit(exact);
			}
			return evaluate<Posit>([&] { return std::pow(static_cast<double>(x), y); },
				[&](unsigned W) { return pow(argument(x, W), exponent(W)); }, x.iszero() ? Saturation::none : Saturation::both);
		}

	} // namespace posit_limbs

	template<unsigned nbits, unsigned es, typename bt>
	posit<nbits,es,bt> pow(posit<nbits,es,bt> x, posit<nbits, es, bt> y) {
		using Posit = posit<nbits, es, bt>;
		return posit_functions::power(x, y, [](Posit a, Posit b) {
			if (a.isnar() || b.isnar()) return Posit(SpecificValue::nar);
			return posit_limbs::power(a, static_cast<double>(b), [&](unsigned W) { return posit_limbs::argument(b, W); });
		});
	}

	template<unsigned nbits, unsigned es, typename bt>
	posit<nbits,es,bt> pow(posit<nbits,es,bt> x, int y) {
		using Posit = posit<nbits, es, bt>;
		return posit_functions::power(x, y, [](Posit a, int b) {
			if (a.isnar()) return a;
			return posit_limbs::power(a, static_cast<double>(b), [&](unsigned) { return b; });
		});
	}

	// y is a double, converted exactly; a NaN y gives NaR
	template<unsigned nbits, unsigned es, typename bt>
	posit<nbits,es,bt> pow(posit<nbits,es,bt> x, double y) {
		using Posit = posit<nbits, es, bt>;
		return posit_functions::power(x, y, [](Posit a, double b) {
			if (a.isnar() || std::isnan(b)) return Posit(SpecificValue::nar);
			return posit_limbs::power(a, b, [&](unsigned) { return posit_limbs::efloat_for<nbits>(b); });
		});
	}

#ifndef UNIVERSAL_MATH_INTEGER_POWER_DEFINED
#define UNIVERSAL_MATH_INTEGER_POWER_DEFINED
template<typename Scalar>
Scalar integer_power(Scalar base, int exponent) {
	if (exponent < 0) {
		base = Scalar(1) / base;
		exponent = -exponent;
	}
	if (exponent == 0) return Scalar(1);
	Scalar power = Scalar(1);
	while (exponent > 1) {
		if (exponent & 0x1) {
			power = base * power;
			base *= base;
			exponent = (exponent - 1) / 2;
		}
		else {
			base *= base;
			exponent /= 2;
		}
	}
	return base * power;
}
#endif // UNIVERSAL_MATH_INTEGER_POWER_DEFINED

}} // namespace sw::universal
