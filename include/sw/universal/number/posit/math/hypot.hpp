#pragma once
// hypot.hpp: the hypotenuse function for posits
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// Correctly rounded at every nbits (#1855): computed by efloat's correctly rounded math library and
// rounded once into the posit by posit_limbs::evaluate, which applies Ziv's test on the posit side.
// The posit's whole precision and range hold. For nbits <= 32 a double answers first, where it can decide.
#include <bit>
#include <cmath>
#include <cstdint>
#include <utility>
#include <universal/number/posit/math/evaluate.hpp>

namespace sw { namespace universal {

	namespace posit_limbs {

		// sqrt(x^2 + y^2) if that is an odd integer below 2^32 times a power of two, and 0 otherwise. No other exact
		// result is a tie between two posits. x and y have at most 30 significant bits
		inline double exact_hypot(double x, double y) noexcept {
			if (x == 0.0 || y == 0.0) return std::fabs(x) + std::fabs(y);
			// odd integers m and n, times 2^e and 2^f
			int e, f;
			std::uint64_t m = static_cast<std::uint64_t>(std::ldexp(std::frexp(std::fabs(x), &e), 53)), n = static_cast<std::uint64_t>(std::ldexp(std::frexp(std::fabs(y), &f), 53));
			e += std::countr_zero(m) - 53; m >>= std::countr_zero(m);
			f += std::countr_zero(n) - 53; n >>= std::countr_zero(n);
			if (e < f) { std::swap(m, n); std::swap(e, f); }
			// The larger power goes into its integer. If that takes 32 bits, the root is odd and takes as many
			if (e - f >= 32 || (m << (e - f)) >> 31 != 0u || n >> 31 != 0u) return 0.0;
			m <<= e - f;
			const std::uint64_t square = m * m + n * n, root = static_cast<std::uint64_t>(std::sqrt(static_cast<double>(square)) + 0.5);
			return (root * root == square) ? std::ldexp(static_cast<double>(root), f) : 0.0;
		}

	} // namespace posit_limbs

	// sqrt(x^2 + y^2), without overflow or underflow in between: hypot(x, y), hypot(y, x) and
	// hypot(x, -y) are the same, and hypot(x, 0) is |x|. NaR in, NaR out.
	template<unsigned nbits, unsigned es, typename bt>
	posit<nbits, es, bt> hypot(posit<nbits, es, bt> x, posit<nbits, es, bt> y) {
		using Posit = posit<nbits, es, bt>;
		return posit_functions::evaluate<posit_functions::function::hypot>(x, y, [](Posit a, Posit b) {
			if (a.isnar() || b.isnar()) return Posit(SpecificValue::nar);
			if constexpr (posit_limbs::exact_doubles<nbits, es>) {
				const double root = posit_limbs::exact_hypot(static_cast<double>(a), static_cast<double>(b));
				if (root != 0.0) return Posit(root);
			}
			return posit_limbs::evaluate<Posit>([&] { return std::hypot(static_cast<double>(a), static_cast<double>(b)); }, [&](unsigned W) { return hypot(posit_limbs::argument(a, W), posit_limbs::argument(b, W)); }, posit_limbs::Saturation::none);
		});
	}

	// sqrt(x^2 + y^2 + z^2)
	template<unsigned nbits, unsigned es, typename bt>
	posit<nbits, es, bt> hypot(posit<nbits, es, bt> x, posit<nbits, es, bt> y, posit<nbits, es, bt> z) {
		using Posit = posit<nbits, es, bt>;
		if (x.isnar() || y.isnar() || z.isnar()) return Posit(SpecificValue::nar);
		// The squares are exact, their sum is formed at 2W bits and its root at 2W, then rounded to W:
		// within 1/2 ulp at W plus a few ulps at 2W of the exact value, inside the +-1 ulp at W that
		// evaluate() tests. The sum is exact unless the scales lie far apart, so an exact result, such
		// as hypot(1, 2, 2) = 3, comes out exact; with the scales far apart the result is not exact.
		// hypot(hypot(x, y), z) would round twice and could not form an exact result on a tie point.
		return posit_limbs::evaluate<Posit>([&](unsigned W) {
			const auto a = efloat_detail::exact_product(posit_limbs::to_efloat(x), posit_limbs::to_efloat(x));
			const auto b = efloat_detail::exact_product(posit_limbs::to_efloat(y), posit_limbs::to_efloat(y));
			const auto c = efloat_detail::exact_product(posit_limbs::to_efloat(z), posit_limbs::to_efloat(z));
			auto sum = a;
			sum.set_precision(2u * W);
			sum = sum + b;
			sum = sum + c;
			auto r = sqrt(sum);
			r.set_precision(W);
			return r;
		});
	}

	// the float and long double variants of the C library: one hypot for posits
	template<unsigned nbits, unsigned es, typename bt>
	posit<nbits, es, bt> hypotf(posit<nbits, es, bt> x, posit<nbits, es, bt> y) { return hypot(x, y); }

	template<unsigned nbits, unsigned es, typename bt>
	posit<nbits, es, bt> hypotl(posit<nbits, es, bt> x, posit<nbits, es, bt> y) { return hypot(x, y); }

}} // namespace sw::universal
