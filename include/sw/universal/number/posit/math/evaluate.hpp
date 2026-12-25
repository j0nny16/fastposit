#pragma once
// evaluate.hpp: a posit function value, correctly rounded, from efloat's correctly rounded math library (#1855)
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// The posit math library computes its functions in efloat, at every nbits: no native floating-point type
// is involved. efloat's functions are correctly rounded at the precision asked for, but a result rounded
// at W bits and then again into the posit is rounded twice, and that can miss the posit's correctly
// rounded value when the exact result lies within an efloat ulp of a posit tie point. evaluate() applies
// Ziv's test on the posit side: the value y = f(x) rounded at W bits is within 1/2 ulp of the exact
// result, so when y - 1 ulp and y + 1 ulp round to the same posit, so does the exact result, and that
// posit is the answer. When they do not, W doubles. The first W carries 30 bits past the posit's
// fraction, so the test fails about once in 2^28 evaluations.
//
// An exact result that sits on a posit tie point never passes the test, at any W. efloat forms exact
// results exactly (exp2 of an integer, hypot of a Pythagorean triple), so after the last retry y is
// rounded as it is, ties to even, which is correct for an exact result; an inexact result as close to
// a tie as 2^-(8 W) relative is not expected for these functions (the table maker's dilemma literature
// puts the hardest cases near 2^-(2 p)).
//
// For the posits of at most 32 bits whose values are all doubles, a double decides nearly every call
// first (evaluate() with an approximation). The <cmath> functions are good to a few units in the last
// place, 2^-50 relative; decided() allows them 2^-44, and applies the same test: when both ends of that
// interval round to the same posit, so does the exact result. The interval holds a posit tie point about
// once in 2^15 calls for posit<32,2>, and more rarely for narrower posits. Those calls are left to efloat,
// so the result does not depend on which <cmath> it was. Most functions ask native_functions.hpp before.
//
// efloat's rounding mode and status flags are per thread; evaluate() rounds to nearest whatever the
// mode, and leaves both as it found them. (The test's 1 ulp margin would hold a directed rounding's
// error as well; rounding to nearest keeps the retries as rare as stated.)
#include <cmath>
#include <universal/number/posit/posit_word.hpp>
#include <universal/number/posit/math/efloat_bridge.hpp>
#include <universal/number/posit/math/native_functions.hpp>
#include <universal/number/efloat/mathlib.hpp>

namespace sw { namespace universal {

	namespace posit_limbs {

		// rounds efloat to nearest while it lives, and puts back efloat's rounding mode and status
		// flags on every exit, an exception from the evaluation included
		class efloat_environment_guard {
		public:
			efloat_environment_guard() noexcept : mode(efloat_rounding_mode), flags(get_efloat_exceptions()) {
				efloat_rounding_mode = RoundingMode::RoundToNearest;
			}
			~efloat_environment_guard() {
				efloat_rounding_mode = mode;
				set_efloat_exceptions(flags);
			}
			efloat_environment_guard(const efloat_environment_guard&) = delete;
			efloat_environment_guard& operator=(const efloat_environment_guard&) = delete;
		private:
			RoundingMode  mode;
			std::uint32_t flags;
		};

		// What an efloat inf or 0 from a valid argument means. efloat's range ends at 2^(2^62), and a
		// posit's well before: an inf is then an overflow, which a posit saturates at +-maxpos, and a 0
		// from a function that is never 0 is an underflow, which saturates at +-minpos. Poles and
		// domain errors are decided by the caller before it evaluates.
		enum class Saturation {
			none,       // an efloat inf is a pole: NaR
			overflow,   // an efloat inf saturates at +-maxpos
			both        // and an efloat 0 at +-minpos: the function is never 0 here
		};

		// the posit nearest f(W), where f(W) returns a function value correctly rounded to nearest at
		// (at least) W bits as an efloat_for<nbits>
		template<typename Posit, typename Function>
		inline Posit evaluate(Function&& f, Saturation saturation = Saturation::none) {
			using E = efloat_for<Posit::nbits>;
			const efloat_environment_guard environment;
			unsigned W = Posit::fbits + 1u + 30u;
			Posit p;
			for (int attempt = 0; ; ++attempt) {
				const E y = f(W);
				if (y.isinf() && saturation != Saturation::none) return Posit(y.sign() < 0 ? SpecificValue::maxneg : SpecificValue::maxpos);
				if (y.iszero() && saturation == Saturation::both) return Posit(y.sign() < 0 ? SpecificValue::minneg : SpecificValue::minpos);
				from_efloat(p, y);
				if (y.iszero() || y.isnan() || y.isinf() || attempt == 3) break;
				// y +- 1 ulp of y's precision: exact at that precision, also where y - ulp leaves y's binade
				const E ulp = ldexp(E(1), static_cast<int>(y.scale()) - static_cast<int>(y.get_precision()) + 1);
				Posit below, above;
				from_efloat(below, y - ulp);
				from_efloat(above, y + ulp);
				if (below == p && above == p) break;
				W *= 2u;
			}
			return p;
		}

		// whether an approximation y of a function value, within 2^-44 of it relative, decides its posit
		template<typename Posit>
		inline bool decided(double y, Posit& p) {
			const double size = std::fabs(y);
			if (!(size > 1.0e-290 && size < 1.0e290)) return false;   // 0, subnormal, inf, NaN
			if constexpr (posit_native::supported<Posit::nbits, Posit::es>) {
				posit_native::code c = 0;
				const bool good = posit_functions::decided<44, Posit::nbits, Posit::es>(y, c);
				p.setbits(c);
				return good;
			}
			else {
				const double margin = size * (1.0 / 17592186044416.0);    // 2^-44
				p = Posit(y - margin);
				return p == Posit(y + margin);
			}
		}

		// what an approximation returns that decides nothing
		inline constexpr double undecided = 1.0e300;

		// An exact result on a tie point: no margin decides it, and efloat would try all its precisions. So a
		// function with such results looks for them first. They have few bits, so a double holds them
		template<unsigned nbits, unsigned es>
		inline constexpr bool exact_doubles = posit_word::fits_double<nbits, es> && posit_word::max_scale<nbits, es> <= 500;

		// the same, where approximation() returns f in double precision
		template<typename Posit, typename Approximation, typename Function>
		inline Posit evaluate(Approximation&& approximation, Function&& f, Saturation saturation) {
			if constexpr (posit_word::fits_double<Posit::nbits, Posit::es>) {
				const double y = static_cast<double>(approximation());
				Posit p;
				if (decided(y, p)) return p;
				// a posit whose square is still a normal double: a NaN is an argument outside the domain, an inf a
				// pole or an overflow, and a 0 either an underflow, in a function that is never 0, or exact
				if constexpr (posit_word::max_scale<Posit::nbits, Posit::es> <= 500) {
					if (std::isnan(y)) return Posit(SpecificValue::nar);
					if (std::isinf(y)) {
						if (saturation == Saturation::none) return Posit(SpecificValue::nar);
						return Posit(y < 0.0 ? SpecificValue::maxneg : SpecificValue::maxpos);
					}
					if (y == 0.0) {
						if (saturation != Saturation::both) return Posit(SpecificValue::zero);
						return Posit(std::signbit(y) ? SpecificValue::minneg : SpecificValue::minpos);
					}
				}
			}
			return evaluate<Posit>(static_cast<Function&&>(f), saturation);
		}

		// x as an efloat that rounds at W bits: exact, since W is wider than the posit's significand
		template<unsigned nbits, unsigned es, typename bt>
		inline efloat_for<nbits> argument(const posit<nbits, es, bt>& x, unsigned W) {
			efloat_for<nbits> e = to_efloat(x);
			e.set_precision(W);
			return e;
		}

	} // namespace posit_limbs

}} // namespace sw::universal
