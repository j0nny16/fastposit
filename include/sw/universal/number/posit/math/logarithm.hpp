#pragma once
// logarithm.hpp: logarithm functions (log, log2, log10, log1p) for posits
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

	// log of 0 or of a negative value, and log1p of -1 or below, are NaR, which takes the place of
	// IEEE-754's -inf and NaN.

	// the natural logarithm
	template<unsigned nbits, unsigned es, typename bt>
	posit<nbits, es, bt> log(posit<nbits, es, bt> x) {
		using Posit = posit<nbits, es, bt>;
		return posit_functions::evaluate<posit_functions::function::log>(x, [](Posit a) {
			if (a.isnar()) return a;
			return posit_limbs::evaluate<Posit>([&] { return std::log(static_cast<double>(a)); }, [&](unsigned W) { return log(posit_limbs::argument(a, W)); }, posit_limbs::Saturation::none);
		});
	}

	// the binary logarithm
	template<unsigned nbits, unsigned es, typename bt>
	posit<nbits, es, bt> log2(posit<nbits, es, bt> x) {
		using Posit = posit<nbits, es, bt>;
		return posit_functions::evaluate<posit_functions::function::log2>(x, [](Posit a) {
			if (a.isnar()) return a;
			return posit_limbs::evaluate<Posit>([&] { return std::log2(static_cast<double>(a)); }, [&](unsigned W) { return log2(posit_limbs::argument(a, W)); }, posit_limbs::Saturation::none);
		});
	}

	// the common logarithm
	template<unsigned nbits, unsigned es, typename bt>
	posit<nbits, es, bt> log10(posit<nbits, es, bt> x) {
		using Posit = posit<nbits, es, bt>;
		return posit_functions::evaluate<posit_functions::function::log10>(x, [](Posit a) {
			if (a.isnar()) return a;
			return posit_limbs::evaluate<Posit>([&] { return std::log10(static_cast<double>(a)); }, [&](unsigned W) { return log10(posit_limbs::argument(a, W)); }, posit_limbs::Saturation::none);
		});
	}

	// log(1 + x), accurate for x near 0
	template<unsigned nbits, unsigned es, typename bt>
	posit<nbits, es, bt> log1p(posit<nbits, es, bt> x) {
		using Posit = posit<nbits, es, bt>;
		return posit_functions::evaluate<posit_functions::function::log1p>(x, [](Posit a) {
			if (a.isnar()) return a;
			return posit_limbs::evaluate<Posit>([&] { return std::log1p(static_cast<double>(a)); }, [&](unsigned W) { return log1p(posit_limbs::argument(a, W)); }, posit_limbs::Saturation::none);
		});
	}

}} // namespace sw::universal
