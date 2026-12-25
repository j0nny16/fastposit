#pragma once
// error_and_gamma.hpp: the error and gamma functions (erf, erfc, tgamma, lgamma) for posits
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// Correctly rounded at every nbits (#1855): computed by efloat's correctly rounded math library and
// rounded once into the posit by posit_limbs::evaluate, which applies Ziv's test on the posit side.
// The posit's whole precision and range hold. For nbits <= 32 a double answers first, where it can decide.
// tgamma and lgamma have poles at 0 and the negative integers, where they are NaR; tgamma and erfc are
// never 0 and saturate at minpos past the posit's range, tgamma and lgamma at maxpos.
#include <cmath>
#include <universal/number/posit/math/evaluate.hpp>

namespace sw { namespace universal {

	namespace posit_limbs {

		// whether gamma has a pole at x
		template<unsigned nbits, unsigned es, typename bt>
		inline bool gamma_pole(const posit<nbits, es, bt>& x) {
			if constexpr (exact_doubles<nbits, es>) {
				const double v = static_cast<double>(x);
				return v <= 0.0 && v == std::trunc(v);
			}
			else return x.isinteger() && (x.iszero() || x.isneg());
		}

		// log|gamma(x)| for an x that is not a pole, from Stirling's series, and a bound for its error. That bound is
		// absolute: close to its zeros the function is a small difference of large numbers. The terms are good to a
		// few units in the last place, 2^-50, and are allowed 2^-44, as every function of <cmath> is here
		inline double log_gamma(double x, double& error) noexcept {
			double z = std::fabs(x), product = 1.0;
			while (z < 8.0) { product *= z; z += 1.0; }          // gamma(z + 1) = z gamma(z)
			const double r = 1.0 / z, s = r * r, l = std::log(z), p = std::log(product);
			// the next term is below 2^-50
			const double series = r * (1.0 / 12.0 - s * (1.0 / 360.0 - s * (1.0 / 1260.0 - s * (1.0 / 1680.0 - s * (1.0 / 1188.0 - s * (691.0 / 360360.0 - s * (1.0 / 156.0)))))));
			double y = (((z - 0.5) * l - z) + 0x1.d67f1c864beb5p-1) + series - p;      // log(2 pi) / 2
			double size = z * (l + 1.0) + std::fabs(p) + 1.0;
			if (x < 0.0) {                                       // gamma(x) gamma(-x) = -pi / (x sin(pi x))
				constexpr double pi = 0x1.921fb54442d18p+1;
				const double a = -x, q = std::log(pi / (a * std::fabs(std::sin(pi * (a - std::round(a))))));
				y = q - y;
				size += std::fabs(q);
			}
			error = size * 0x1p-44;
			return y;
		}

	} // namespace posit_limbs

	// the error function
	template<unsigned nbits, unsigned es, typename bt>
	posit<nbits, es, bt> erf(posit<nbits, es, bt> x) {
		using Posit = posit<nbits, es, bt>;
		return posit_functions::remembered(x, [](Posit a) {
			if (a.isnar()) return a;
			return posit_limbs::evaluate<Posit>([&] { return std::erf(static_cast<double>(a)); }, [&](unsigned W) { return erf(posit_limbs::argument(a, W)); }, posit_limbs::Saturation::none);
		});
	}

	// the complementary error function, 1 - erf(x)
	template<unsigned nbits, unsigned es, typename bt>
	posit<nbits, es, bt> erfc(posit<nbits, es, bt> x) {
		using Posit = posit<nbits, es, bt>;
		return posit_functions::remembered(x, [](Posit a) {
			if (a.isnar()) return a;
			return posit_limbs::evaluate<Posit>([&] { return std::erfc(static_cast<double>(a)); }, [&](unsigned W) { return erfc(posit_limbs::argument(a, W)); }, posit_limbs::Saturation::both);
		});
	}

	// the gamma function
	template<unsigned nbits, unsigned es, typename bt>
	posit<nbits, es, bt> tgamma(posit<nbits, es, bt> x) {
		using Posit = posit<nbits, es, bt>;
		return posit_functions::remembered(x, [](Posit a) {
			if (a.isnar()) return a;
			if (posit_limbs::gamma_pole(a)) return Posit(SpecificValue::nar);
			if constexpr (posit_limbs::exact_doubles<nbits, es>) {
				const double v = static_cast<double>(a);
				if (v <= 23.0 && v == std::trunc(v)) {       // 22! has 51 significant bits
					double factorial = 1.0;
					for (double i = 2.0; i < v; i += 1.0) factorial *= i;
					return Posit(factorial);
				}
			}
			return posit_limbs::evaluate<Posit>([&] { const double y = std::tgamma(static_cast<double>(a)); return (y != 0.0) ? y : posit_limbs::undecided; }, [&](unsigned W) { return tgamma(posit_limbs::argument(a, W)); }, posit_limbs::Saturation::both);
		});
	}

	// the logarithm of |gamma(x)|
	template<unsigned nbits, unsigned es, typename bt>
	posit<nbits, es, bt> lgamma(posit<nbits, es, bt> x) {
		using Posit = posit<nbits, es, bt>;
		return posit_functions::remembered(x, [](Posit a) {
			if (a.isnar()) return a;
			if (posit_limbs::gamma_pole(a)) return Posit(SpecificValue::nar);
			// not std::lgamma: it writes the global signgam, and loses its relative accuracy at the zeros
			if constexpr (posit_limbs::exact_doubles<nbits, es>) {
				const double v = static_cast<double>(a);
				if (v == 1.0 || v == 2.0) return Posit(0);
				double error;
				const double y = posit_limbs::log_gamma(v, error);
				if (y - error > 0.0 || y + error < 0.0) {
					const Posit p(y - error);
					if (p == Posit(y + error)) return p;
				}
			}
			return posit_limbs::evaluate<Posit>([&](unsigned W) { return lgamma(posit_limbs::argument(a, W)); }, posit_limbs::Saturation::overflow);
		});
	}

}} // namespace sw::universal
