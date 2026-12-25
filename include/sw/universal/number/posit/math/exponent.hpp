#pragma once
// exponent.hpp: exponential functions (exp, exp2, exp10, expm1) for posits
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// Correctly rounded at every nbits (#1855): computed by efloat's correctly rounded math library and
// rounded once into the posit by posit_limbs::evaluate, which applies Ziv's test on the posit side.
// The posit's whole precision and range hold. For nbits <= 32 a double answers first, where it can decide.
#include <universal/number/posit/math/evaluate.hpp>

namespace sw { namespace universal {

	// Past the posit's range the result saturates at maxpos, and below it at minpos: a posit rounds no
	// nonzero value to 0. Far enough out efloat's own range ends too (2^(2^62)): its inf and 0 are
	// then an overflow and an underflow, which saturate as well (Saturation::both).

	// e^x
	template<unsigned nbits, unsigned es, typename bt>
	posit<nbits, es, bt> exp(posit<nbits, es, bt> x) {
		using Posit = posit<nbits, es, bt>;
		return posit_functions::evaluate<posit_functions::function::exp>(x, [](Posit a) {
			if (a.isnar()) return a;
			return posit_limbs::evaluate<Posit>([&] { return std::exp(static_cast<double>(a)); }, [&](unsigned W) { return exp(posit_limbs::argument(a, W)); }, posit_limbs::Saturation::both);
		});
	}

	// 2^x
	template<unsigned nbits, unsigned es, typename bt>
	posit<nbits, es, bt> exp2(posit<nbits, es, bt> x) {
		using Posit = posit<nbits, es, bt>;
		return posit_functions::evaluate<posit_functions::function::exp2>(x, [](Posit a) {
			if (a.isnar()) return a;
			if constexpr (posit_limbs::exact_doubles<nbits, es>) {
				const double v = static_cast<double>(a);
				if (std::fabs(v) < 1000.0 && v == std::trunc(v)) return Posit(std::ldexp(1.0, static_cast<int>(v)));
			}
			return posit_limbs::evaluate<Posit>([&] { return std::exp2(static_cast<double>(a)); }, [&](unsigned W) { return exp2(posit_limbs::argument(a, W)); }, posit_limbs::Saturation::both);
		});
	}

	// 10^x
	template<unsigned nbits, unsigned es, typename bt>
	posit<nbits, es, bt> exp10(posit<nbits, es, bt> x) {
		using Posit = posit<nbits, es, bt>;
		return posit_functions::evaluate<posit_functions::function::exp10>(x, [](Posit a) {
			if (a.isnar()) return a;
			if constexpr (posit_limbs::exact_doubles<nbits, es>) {
				const double v = static_cast<double>(a);
				if (v >= 0.0 && v <= 22.0 && v == std::trunc(v)) {   // 5^22 has 52 bits
					double power = 1.0;
					for (int i = static_cast<int>(v); i > 0; --i) power *= 10.0;
					return Posit(power);
				}
			}
			return posit_limbs::evaluate<Posit>([&] { return std::pow(10.0, static_cast<double>(a)); }, [&](unsigned W) { return exp10(posit_limbs::argument(a, W)); }, posit_limbs::Saturation::both);
		});
	}

	// e^x - 1, accurate for x near 0
	template<unsigned nbits, unsigned es, typename bt>
	posit<nbits, es, bt> expm1(posit<nbits, es, bt> x) {
		using Posit = posit<nbits, es, bt>;
		return posit_functions::evaluate<posit_functions::function::expm1>(x, [](Posit a) {
			if (a.isnar()) return a;
			// expm1 > -1: only an overflow leaves the range
			return posit_limbs::evaluate<Posit>([&] { return std::expm1(static_cast<double>(a)); }, [&](unsigned W) { return expm1(posit_limbs::argument(a, W)); }, posit_limbs::Saturation::overflow);
		});
	}

}} // namespace sw::universal
