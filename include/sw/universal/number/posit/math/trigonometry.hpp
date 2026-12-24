#pragma once
// trigonometry.hpp: trigonometric functions (sin, cos, tan, asin, acos, atan, atan2, cot, sec, csc) for posits
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// Correctly rounded at every nbits (#1855): computed by efloat's correctly rounded math library and
// rounded once into the posit by posit_limbs::evaluate, which applies Ziv's test on the posit side.
// The posit's whole precision and range hold. For nbits <= 32 a double answers first, where it can decide.
// The argument reduction is efloat's, exact at any magnitude (Payne-Hanek), so sin(x) is correct for
// every posit x. asin and acos of |x| > 1 are NaR.
#include <math/constants/double_constants.hpp>  // posit.hpp users get d_pi and friends through here
#include <universal/number/posit/math/evaluate.hpp>

namespace sw { namespace universal {

	// the sine
	template<unsigned nbits, unsigned es, typename bt>
	posit<nbits, es, bt> sin(posit<nbits, es, bt> x) {
		using Posit = posit<nbits, es, bt>;
		return posit_functions::evaluate<posit_functions::function::sin>(x, [](Posit a) {
			if (a.isnar()) return a;
			return posit_limbs::evaluate<Posit>([&] { return std::sin(static_cast<double>(a)); }, [&](unsigned W) { return sin(posit_limbs::argument(a, W)); }, posit_limbs::Saturation::none);
		});
	}

	// the cosine
	template<unsigned nbits, unsigned es, typename bt>
	posit<nbits, es, bt> cos(posit<nbits, es, bt> x) {
		using Posit = posit<nbits, es, bt>;
		return posit_functions::evaluate<posit_functions::function::cos>(x, [](Posit a) {
			if (a.isnar()) return a;
			return posit_limbs::evaluate<Posit>([&] { return std::cos(static_cast<double>(a)); }, [&](unsigned W) { return cos(posit_limbs::argument(a, W)); }, posit_limbs::Saturation::none);
		});
	}

	// the tangent
	template<unsigned nbits, unsigned es, typename bt>
	posit<nbits, es, bt> tan(posit<nbits, es, bt> x) {
		using Posit = posit<nbits, es, bt>;
		return posit_functions::evaluate<posit_functions::function::tan>(x, [](Posit a) {
			if (a.isnar()) return a;
			return posit_limbs::evaluate<Posit>([&] { return std::tan(static_cast<double>(a)); }, [&](unsigned W) { return tan(posit_limbs::argument(a, W)); }, posit_limbs::Saturation::none);
		});
	}

	// the arc sine, in [-pi/2, pi/2]
	template<unsigned nbits, unsigned es, typename bt>
	posit<nbits, es, bt> asin(posit<nbits, es, bt> x) {
		using Posit = posit<nbits, es, bt>;
		return posit_functions::evaluate<posit_functions::function::asin>(x, [](Posit a) {
			if (a.isnar()) return a;
			return posit_limbs::evaluate<Posit>([&] { return std::asin(static_cast<double>(a)); }, [&](unsigned W) { return asin(posit_limbs::argument(a, W)); }, posit_limbs::Saturation::none);
		});
	}

	// the arc cosine, in [0, pi]
	template<unsigned nbits, unsigned es, typename bt>
	posit<nbits, es, bt> acos(posit<nbits, es, bt> x) {
		using Posit = posit<nbits, es, bt>;
		return posit_functions::evaluate<posit_functions::function::acos>(x, [](Posit a) {
			if (a.isnar()) return a;
			return posit_limbs::evaluate<Posit>([&] { return std::acos(static_cast<double>(a)); }, [&](unsigned W) { return acos(posit_limbs::argument(a, W)); }, posit_limbs::Saturation::none);
		});
	}

	// the arc tangent, in (-pi/2, pi/2)
	template<unsigned nbits, unsigned es, typename bt>
	posit<nbits, es, bt> atan(posit<nbits, es, bt> x) {
		using Posit = posit<nbits, es, bt>;
		return posit_functions::evaluate<posit_functions::function::atan>(x, [](Posit a) {
			if (a.isnar()) return a;
			return posit_limbs::evaluate<Posit>([&] { return std::atan(static_cast<double>(a)); }, [&](unsigned W) { return atan(posit_limbs::argument(a, W)); }, posit_limbs::Saturation::none);
		});
	}

	// the angle of the point (x, y), in [-pi, pi]; NaR in, NaR out
	template<unsigned nbits, unsigned es, typename bt>
	posit<nbits, es, bt> atan2(posit<nbits, es, bt> y, posit<nbits, es, bt> x) {
		using Posit = posit<nbits, es, bt>;
		return posit_functions::evaluate<posit_functions::function::atan2>(y, x, [](Posit a, Posit b) {
			if (a.isnar() || b.isnar()) return Posit(SpecificValue::nar);
			return posit_limbs::evaluate<Posit>([&] { return std::atan2(static_cast<double>(a), static_cast<double>(b)); }, [&](unsigned W) { return atan2(posit_limbs::argument(a, W), posit_limbs::argument(b, W)); }, posit_limbs::Saturation::none);
		});
	}

	// the cotangent: 1 / tan(x) of tan at 2W bits, divided at 2W and rounded to W, which stays within the
	// 1 ulp at W that evaluate() tests; a zero of tan is a pole, NaR
	template<unsigned nbits, unsigned es, typename bt>
	posit<nbits, es, bt> cot(posit<nbits, es, bt> x) {
		using Posit = posit<nbits, es, bt>;
		return posit_functions::evaluate<posit_functions::function::cot>(x, [](Posit a) {
			if (a.isnar()) return a;
			return posit_limbs::evaluate<Posit>([&] { return 1.0 / std::tan(static_cast<double>(a)); }, [&](unsigned W) {
				const auto t = tan(posit_limbs::argument(a, 2u * W));
				auto r = decltype(t)(1) / t;
				r.set_precision(W);
				return r;
			}, posit_limbs::Saturation::none);
		});
	}

	// the secant: 1 / cos(x) of cos at 2W bits, divided at 2W and rounded to W, which stays within the
	// 1 ulp at W that evaluate() tests; a zero of cos is a pole, NaR
	template<unsigned nbits, unsigned es, typename bt>
	posit<nbits, es, bt> sec(posit<nbits, es, bt> x) {
		using Posit = posit<nbits, es, bt>;
		return posit_functions::evaluate<posit_functions::function::sec>(x, [](Posit a) {
			if (a.isnar()) return a;
			return posit_limbs::evaluate<Posit>([&] { return 1.0 / std::cos(static_cast<double>(a)); }, [&](unsigned W) {
				const auto t = cos(posit_limbs::argument(a, 2u * W));
				auto r = decltype(t)(1) / t;
				r.set_precision(W);
				return r;
			}, posit_limbs::Saturation::none);
		});
	}

	// the cosecant: 1 / sin(x) of sin at 2W bits, divided at 2W and rounded to W, which stays within the
	// 1 ulp at W that evaluate() tests; a zero of sin is a pole, NaR
	template<unsigned nbits, unsigned es, typename bt>
	posit<nbits, es, bt> csc(posit<nbits, es, bt> x) {
		using Posit = posit<nbits, es, bt>;
		return posit_functions::evaluate<posit_functions::function::csc>(x, [](Posit a) {
			if (a.isnar()) return a;
			return posit_limbs::evaluate<Posit>([&] { return 1.0 / std::sin(static_cast<double>(a)); }, [&](unsigned W) {
				const auto t = sin(posit_limbs::argument(a, 2u * W));
				auto r = decltype(t)(1) / t;
				r.set_precision(W);
				return r;
			}, posit_limbs::Saturation::none);
		});
	}

}} // namespace sw::universal
