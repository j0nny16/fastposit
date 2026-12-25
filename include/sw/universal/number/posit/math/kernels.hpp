// kernels.hpp: mathematical functions of doubles, as precise as rounding them to a posit requires
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// No include guard: native_functions.hpp includes this file for one double, and batch/functions.hpp for four. A
// function for four needs an attribute that one for a single double must not have, and a template cannot choose it.
// The including file defines
//   POSIT_KERNEL            how a function is declared
//   POSIT_KERNEL_NAMESPACE  the namespace of the kernels, in sw::universal::posit_functions
// and passes the lanes as L: V, one or more numbers, with + - * /, array, whether many follow each other, and
//   set(c)  fma(a, b, c) = a b + c  fnma(a, b, c) = c - a b  sqrt  abs  min  max   (a NaN in the last operand stays)
//   copysign(a, b)    a >= 0 with the sign of b
//   less(a, b)        a mask for select(mask, a, b), keep(mask, a), 0 elsewhere, and drop(mask, a), 0 there
//   if_less(a, b, y)  y, or NaN where a < b does not hold
//   flip_odd(x, k)    -x where k is odd        swap_odd(a, b, k)    exchanges a and b there
//   power(k)          2^(k / steps)
//   floor  ceil  trunc    for the functions of these names only
//   split(x, e, m)    x = 2^e m, and returns 2^-e. With tables also the inverse of a number close to m, and the
//                     logarithm of that number
// where k is an integer in the lowest bits of a double, as adding shift leaves it there.
//
// What a kernel returns is within tolerance<level> of the function value, relative. The caller rounds both ends of that
// interval, and has the posit if they agree. Otherwise it goes on to the next level, and at last to efloat. A result
// that a posit cannot hold is larger than maxpos or smaller than minpos in magnitude, with the right sign. NaN stands
// for NaR, and for arguments that a kernel leaves to others. Arguments have at most 30 significant bits and are smaller
// than 2^481. No kernel for doubles needs a fused product, and none is wrong with one. Those for floats need them, and
// take posits of at most 16 bits up to 2^56.
//
// The polynomials are minimax for the relative error of the result, found with the Remez algorithm.
#include <bit>
#include <cstddef>

namespace sw { namespace universal { namespace posit_functions { namespace POSIT_KERNEL_NAMESPACE {

	template<typename L, precision level>
	struct kernels {
		using V = typename L::V;

		static constexpr bool floats = level == precision::single;

		// adding this to a much smaller number rounds it to an integer, which is then in the lowest bits of the sum
		static constexpr double shift = floats ? 0x1.8p23 : 0x1.8p52;
		static constexpr double ln2 = 0x1.62e42fefa39efp-1, log2e = 0x1.71547652b82fep+0;

		// c[first] + c[first + 1] x + ... with p[i] = x^(2^i): halves that do not wait for each other
		template<std::size_t first, std::size_t count, std::size_t n>
		POSIT_KERNEL V part(const V* p, const double (&c)[n]) noexcept {
			if constexpr (count == 1u) return L::set(c[first]);
			else {
				constexpr std::size_t half = std::bit_ceil(count) / 2u;
				return L::fma(part<first + half, count - half>(p, c), p[std::countr_zero(half)], part<first, half>(p, c));
			}
		}
		// y x^count + c[count - 1] x^(count - 1) + ... + c[0]
		template<std::size_t count, std::size_t n>
		POSIT_KERNEL V one_by_one(V y, V x, const double (&c)[n]) noexcept {
			if constexpr (count == 0u) return y;
			else return one_by_one<count - 1u>(L::fma(y, x, L::set(c[count - 1u])), x, c);
		}
		// For one number the time counts until the result is there. In an array the next elements fill the waiting time, and
		// the scheme with the fewest products is the fastest
		template<std::size_t n>
		POSIT_KERNEL V polynomial(V x, const double (&c)[n]) noexcept {
			if constexpr (L::array) return one_by_one<n - 1u>(L::set(c[n - 1u]), x, c);
			else {
				V p[4];
				p[0] = x;
				if constexpr (n > 2u) p[1] = x * x;
				if constexpr (n > 4u) p[2] = p[1] * p[1];
				if constexpr (n > 8u) p[3] = p[2] * p[2];
				return part<0, n>(p, c);
			}
		}
		template<std::size_t a, std::size_t b, std::size_t c>
		POSIT_KERNEL V polynomial(V x, const double (&coarse)[a], const double (&quick)[b], const double (&fine)[c]) noexcept {
			if constexpr (level <= precision::coarse) return polynomial(x, coarse);
			else if constexpr (level == precision::quick) return polynomial(x, quick);
			else return polynomial(x, fine);
		}

		POSIT_KERNEL V held(V x, double low, double high) noexcept { return L::min(L::set(high), L::max(L::set(low), x)); }

		/////////////////////////////////////////////////////////////////////////////////
		// the exponential functions

		// e^r - 1 for |r| <= ln(2) / (2 steps). With one step the error is relative to this, and else to e^r
		POSIT_KERNEL V small_expm1(V r) noexcept {
			if constexpr (L::steps == 1) {
				static constexpr double coarse[] = { 0x1.0000002d9374p-1, 0x1.555555a65d4cdp-3, 0x1.55549ef7afb9cp-5, 0x1.11101dadccda2p-7, 0x1.6d834b2f6ec7bp-10, 0x1.a2a31b737b99fp-13 };
				static constexpr double quick[]  = { 0x1.fffffffff5e4dp-2, 0x1.555555554c26p-3, 0x1.5555557749cb7p-5, 0x1.111111427aaf8p-7, 0x1.6c16464bc4b34p-10, 0x1.a018f4a97436ap-13, 0x1.a164b08f8a8f3p-16, 0x1.73bff1452c364p-19 };
				static constexpr double fine[]   = { 0x1.0000000000009p-1, 0x1.5555555555558p-3, 0x1.55555555503e3p-5, 0x1.111111110f803p-7, 0x1.6c16c18601e8cp-10, 0x1.a01a01b00c2c6p-13, 0x1.a01993b37a9cap-16, 0x1.71ddf6b3f10d1p-19, 0x1.28b410d73d492p-22, 0x1.af632ad6abee8p-26 };
				return L::fma(r * r, polynomial(r, coarse, quick, fine), r);
			}
			else {
				static_assert(L::steps == 64);
				static constexpr double coarse[] = { 0x1.ffff09f62f81dp-2 };
				static constexpr double quick[]  = { 0x1.0000000006d88p-1, 0x1.555571d82c291p-3, 0x1.5555210b15ce1p-5 };
				static constexpr double fine[]   = { 0x1.000000000031ap-1, 0x1.55555556a2809p-3, 0x1.55554700a82acp-5, 0x1.10a27eacc8045p-7 };
				return L::fma(r * r, polynomial(r, coarse, quick, fine), r);
			}
		}
		// the same, with an error that is relative to e^r - 1
		POSIT_KERNEL V precise_expm1(V r) noexcept {
			if constexpr (L::steps == 1) return small_expm1(r);
			else {
				static constexpr double coarse[] = { 0x1.00002901c4078p-1, 0x1.555576238b28p-3 };
				static constexpr double quick[]  = { 0x1.fffffffffd5f6p-2, 0x1.5555555554952p-3, 0x1.555576238af7fp-5, 0x1.111123d00afa2p-7 };
				static constexpr double fine[]   = { 0x1.ffffffffff87ep-2, 0x1.5555555554dd4p-3, 0x1.55555d24e8043p-5, 0x1.111120b036617p-7, 0x1.041049b1cf80ep-10 };
				return L::fma(r * r, polynomial(r, coarse, quick, fine), r);
			}
		}
		// x = k ln(2) / steps + r
		POSIT_KERNEL V minus_ln2(V x, V& k) noexcept {
			k = L::fma(x, L::set(log2e * L::steps), L::set(shift));
			const V n = k - L::set(shift);
			// one constant for ln(2) is off by 2^-45 at most here. Or 36 bits of it, whose product with n is exact, and the
			// next 53. Or for floats 24 bits and the next
			if constexpr (floats) return L::fnma(n, L::set(-0x1.05c61p-29 / L::steps), L::fnma(n, L::set(0x1.62e43p-1 / L::steps), x));
			else if constexpr (level != precision::fine) return L::fnma(n, L::set(ln2 / L::steps), x);
			else return L::fnma(n, L::set(0x1.cf79abc9e3b3ap-40 / L::steps), L::fnma(n, L::set(0x1.62e42fefap-1 / L::steps), x));
		}
		// Bounds on the arguments, so that the results stay below 2^490: past every maxpos served here, and far from the
		// limits of a double. For floats 2^99, with the same properties
		static constexpr double natural = floats ? 68.6 : 339.0, binary = floats ? 99.0 : 489.0, decimal = floats ? 29.8 : 147.0;

		POSIT_KERNEL V exp(V x) noexcept {
			V k;
			const V q = small_expm1(minus_ln2(held(x, -natural, natural), k)), p = L::power(k);
			return L::fma(p, q, p);
		}
		POSIT_KERNEL V exp2(V x) noexcept {
			x = held(x, -binary, binary);
			const V k = x + L::set(shift / L::steps);
			const V q = small_expm1((x - (k - L::set(shift / L::steps))) * L::set(ln2)), p = L::power(k);
			return L::fma(p, q, p);
		}
		POSIT_KERNEL V exp10(V x) noexcept {
			x = held(x, -decimal, decimal);
			const V k = L::fma(x, L::set(0x1.a934f0979a371p+1 * L::steps), L::set(shift)), n = k - L::set(shift);
			V r;
			if constexpr (floats) r = L::fnma(n, L::set(-0x1.ec10cp-27 / L::steps), L::fnma(n, L::set(0x1.344136p-2 / L::steps), x));
			else if constexpr (level != precision::fine) r = L::fnma(n, L::set(0x1.34413509f79ffp-2 / L::steps), x);
			else r = L::fnma(n, L::set(-0x1.80433b83b532ap-44 / L::steps), L::fnma(n, L::set(0x1.34413509f8p-2 / L::steps), x));
			const V q = small_expm1(r * L::set(0x1.26bb1bbb55516p+1)), p = L::power(k);
			return L::fma(p, q, p);
		}
		POSIT_KERNEL V expm1(V x) noexcept {
			V k;
			const V q = precise_expm1(minus_ln2(held(x, -60.0, natural), k)), p = L::power(k);
			return L::fma(p, q, p - L::set(1.0));
		}
		// with t = e^2x - 1. Beyond 25 the result is 1
		POSIT_KERNEL V tanh(V x) noexcept {
			const V t = expm1(held(x + x, -50.0, 50.0));
			return t / (t + L::set(2.0));
		}
		POSIT_KERNEL V sinh(V x) noexcept {
			const V t = expm1(L::abs(x));
			return L::copysign((t + t / (t + L::set(1.0))) * L::set(0.5), x);
		}
		POSIT_KERNEL V cosh(V x) noexcept {
			const V t = exp(L::abs(x));
			return (t + L::set(1.0) / t) * L::set(0.5);
		}

		/////////////////////////////////////////////////////////////////////////////////
		// the logarithms

		// log(x + lost) = e ln(2) + c + rest, for x > 0 and lost much smaller. e and c are 0 near 1
		struct pieces { V e, c, rest; };
		template<bool exact>
		POSIT_KERNEL pieces logarithm(V x, [[maybe_unused]] V lost) noexcept {
			if constexpr (L::tables) {
				// a number c next to x / 2^e, with a short inverse
				static constexpr double coarse[] = { -0x1.00017f7c98b24p-1, 0x1.5557216d32485p-2 };
				static constexpr double quick[]  = { -0x1.fffffff8d7c5ep-2, 0x1.555554a1be5f3p-2, -0x1.00085d1597e9cp-2, 0x1.9e32a97b12ff4p-3 };
				static constexpr double fine[]   = { -0x1.fffffffffee35p-2, 0x1.555555553bd79p-2, -0x1.000002bd45aebp-2, 0x1.999b07f98df5dp-3, -0x1.528a705ae127cp-3 };
				V e, m, inverse, c;
				const V down = L::split(x, e, m, inverse, c);
				V f;
				if constexpr (exact || level != precision::fine) f = L::fma(m, inverse, L::set(-1.0));
				else {   // m has as many bits as a double, too many for this product. The upper 30 have an exact one
					const V upper = (m + L::set(0x1.8p23)) - L::set(0x1.8p23);
					f = L::fma(upper, inverse, L::set(-1.0)) + (m - upper) * inverse;
				}
				if constexpr (!exact) f = L::fma(lost, down * inverse, f);
				return { e, c, L::fma(f * f, polynomial(f, coarse, quick, fine), f) };
			}
			else {
				// twice the inverse hyperbolic tangent of s = f / (2 + f)
				static constexpr double coarse[] = { 0x1.55557accdd4dbp-1, 0x1.995ae073ff628p-2, 0x1.32708348167c7p-2 };
				static constexpr double quick[]  = { 0x1.55555555f34e9p-1, 0x1.999996d215089p-2, 0x1.2494156b85d62p-2, 0x1.c6254d215354ep-3, 0x1.9198ab4b14f73p-3 };
				static constexpr double fine[]   = { 0x1.55555555541b3p-1, 0x1.999999a18397bp-2, 0x1.249241b637003p-2, 0x1.c722818766b86p-3, 0x1.7326df3289b15p-3, 0x1.58db357e1b3acp-3 };
				V e, m;
				const V down = L::split(x, e, m);
				V f = m - L::set(1.0);
				if constexpr (!exact) f = L::fma(lost, down, f);
				const V s = f / (f + L::set(2.0)), z = s * s;
				return { e, L::set(0.0), L::fma(s * z, polynomial(z, coarse, quick, fine), s + s) };
			}
		}
		POSIT_KERNEL V times_ln2(const pieces& p) noexcept {
			if constexpr (L::tables) return L::fma(p.e, L::set(ln2), p.c) + p.rest;
			else return L::fma(p.e, L::set(ln2), p.rest);
		}
		POSIT_KERNEL V fraction(const pieces& p) noexcept {
			if constexpr (L::tables) return p.c + p.rest;
			else return p.rest;
		}
		// NaN where x is not positive
		POSIT_KERNEL V positive(V x, V y) noexcept { return L::if_less(L::set(0.0), x, y); }

		POSIT_KERNEL V log(V x) noexcept { return positive(x, times_ln2(logarithm<true>(x, x))); }
		POSIT_KERNEL V log2(V x) noexcept {
			const pieces p = logarithm<true>(x, x);
			return positive(x, L::fma(fraction(p), L::set(log2e), p.e));
		}
		POSIT_KERNEL V log10(V x) noexcept {
			const pieces p = logarithm<true>(x, x);
			return positive(x, L::fma(p.e, L::set(0x1.34413509f79ffp-2), fraction(p) * L::set(0x1.bcb7b1526e50ep-2)));
		}
		// for x > -1. What 1 + x loses in the sum goes into the reduced argument
		POSIT_KERNEL V sum_log1p(V x) noexcept {
			const V u = x + L::set(1.0), z = u - L::set(1.0);
			return times_ln2(logarithm<false>(u, (L::set(1.0) - (u - z)) + (x - z)));
		}
		POSIT_KERNEL V log1p(V x) noexcept { return positive(x + L::set(1.0), sum_log1p(x)); }

		POSIT_KERNEL V asinh(V x) noexcept {
			const V a = L::abs(x), s = a * a;
			return L::copysign(sum_log1p(a + s / (L::set(1.0) + L::sqrt(s + L::set(1.0)))), x);
		}
		POSIT_KERNEL V acosh(V x) noexcept {
			const V t = x - L::set(1.0);
			return positive(x, sum_log1p(t + L::sqrt(L::fma(t, t, t + t))));         // the root of a negative number is NaN
		}
		POSIT_KERNEL V atanh(V x) noexcept {
			const V a = L::abs(x), y = sum_log1p((a + a) / (L::set(1.0) - a)) * L::set(0.5);
			return L::if_less(a, L::set(1.0), L::copysign(y, x));
		}

		/////////////////////////////////////////////////////////////////////////////////
		// the trigonometric functions

		// Up to here two constants for pi reduce an argument exactly enough. For a coarse kernel one is enough: the
		// posits it serves have 14 significant bits and stay 2^-18 away from multiples of pi / 2. Larger ones are NaN
		static constexpr double limit = (level <= precision::coarse) ? 512.0 : 8192.0;
		POSIT_KERNEL V reducible(V x, V y) noexcept { return L::if_less(L::abs(x), L::set(limit), y); }
		// x - n pi, for n with one bit after the point at most
		POSIT_KERNEL V minus_pi(V x, V n) noexcept {
			if constexpr (floats) return L::fnma(n, L::set(-0x1.777a5cp-24), L::fnma(n, L::set(0x1.921fb6p+1), x));
			else if constexpr (level == precision::coarse) return L::fnma(n, L::set(0x1.921fb54442d18p+1), x);
			else return L::fnma(n, L::set(0x1.68c234c4c6629p-38), L::fnma(n, L::set(0x1.921fb5444p+1), x));
		}

		// sin(r) for |r| <= pi / 2
		POSIT_KERNEL V half_sine(V r) noexcept {
			static constexpr double coarse[] = { -0x1.55554dd71da2fp-3, 0x1.110ef9eafee51p-7, -0x1.9f71d269866c4p-13, 0x1.5da7d2e1d0d24p-19 };
			static constexpr double quick[]  = { -0x1.555555554cb52p-3, 0x1.1111110bbfbddp-7, -0x1.a019fdcca945ap-13, 0x1.71dd075b38abdp-19, -0x1.ae0583993b72cp-26, 0x1.52e55279505fep-33 };
			static constexpr double fine[]   = { -0x1.55555555554a8p-3, 0x1.111111110a551p-7, -0x1.a01a019a64237p-13, 0x1.71de3806339b3p-19, -0x1.ae635582e4c03p-26, 0x1.60e6b88a196f8p-33, -0x1.9f144e68c764ap-41 };
			const V z = r * r;
			return L::fma(r * z, polynomial(z, coarse, quick, fine), r);
		}
		POSIT_KERNEL V near_sine(V x) noexcept {
			const V k = L::fma(x, L::set(0x1.45f306dc9c883p-2), L::set(shift));
			return L::flip_odd(half_sine(minus_pi(x, k - L::set(shift))), k);
		}
		POSIT_KERNEL V near_cosine(V x) noexcept {                         // cos((n - 1/2) pi + r) = (-1)^n sin(r)
			const V k = L::fma(x, L::set(0x1.45f306dc9c883p-2), L::set(0.5)) + L::set(shift);
			return L::flip_odd(half_sine(minus_pi(x, (k - L::set(shift)) - L::set(0.5))), k);
		}
		// numerator and denominator of the tangent
		struct quotient { V over, under; };
		POSIT_KERNEL quotient near_tangent(V x) noexcept {
			static constexpr double coarse_sine[]   = { -0x1.5555453a4f09ap-3, 0x1.1106b97f3e101p-7, -0x1.9906bed014abp-13 };
			static constexpr double quick_sine[]    = { -0x1.5555555552e37p-3, 0x1.1111110cdb0f1p-7, -0x1.a019f9455f82ep-13, 0x1.71d75245a256ep-19, -0x1.a95051533018cp-26 };
			static constexpr double fine_sine[]     = { -0x1.555555555554cp-3, 0x1.111111110fb4ap-7, -0x1.a01a019c2fea4p-13, 0x1.71de356eb0de6p-19, -0x1.ae5e4bb84bc9dp-26, 0x1.5d87440c807b4p-33 };
			static constexpr double coarse_cosine[] = { 0x1.55554ee108efep-5, -0x1.6c0e77b70c526p-10, 0x1.9a6f17ef954a1p-16 };
			static constexpr double quick_cosine[]  = { 0x1.55555552c1bc8p-5, -0x1.6c16bbada4bap-10, 0x1.a012ce8396b26p-16, -0x1.2474c7e0d1063p-22 };
			static constexpr double fine_cosine[]   = { 0x1.5555555554a25p-5, -0x1.6c16c169ae15cp-10, 0x1.a019fcd8b7147p-16, -0x1.27e10836e8fb1p-22, 0x1.1c062c4aac8adp-29 };
			const V k = L::fma(x, L::set(0x1.45f306dc9c883p-1), L::set(shift));
			const V r = minus_pi(x, (k - L::set(shift)) * L::set(0.5)), z = r * r;
			quotient q = { L::fma(r * z, polynomial(z, coarse_sine, quick_sine, fine_sine), r),
			               L::fma(z * z, polynomial(z, coarse_cosine, quick_cosine, fine_cosine), L::fnma(z, L::set(0.5), L::set(1.0))) };
			L::swap_odd(q.over, q.under, k);
			q.over = L::flip_odd(q.over, k);
			return q;
		}

		POSIT_KERNEL V sin(V x) noexcept { return reducible(x, near_sine(x)); }
		POSIT_KERNEL V cos(V x) noexcept { return reducible(x, near_cosine(x)); }
		POSIT_KERNEL V csc(V x) noexcept { return reducible(x, L::set(1.0) / near_sine(x)); }
		POSIT_KERNEL V sec(V x) noexcept { return reducible(x, L::set(1.0) / near_cosine(x)); }
		POSIT_KERNEL V tan(V x) noexcept { const quotient q = near_tangent(x); return reducible(x, q.over / q.under); }
		POSIT_KERNEL V cot(V x) noexcept { const quotient q = near_tangent(x); return reducible(x, q.under / q.over); }

		// the angle of a point (x, y) in the first quadrant
		POSIT_KERNEL V angle(V y, V x) noexcept {
			static constexpr double coarse[] = { -0x1.55546a63a8f36p-2, 0x1.992267827ffbbp-3, -0x1.1be7124086e54p-3, 0x1.470b2ff641a01p-4 };
			static constexpr double quick[]  = { -0x1.55555555294bep-2, 0x1.99999943158ddp-3, -0x1.24922fec1f3aep-3, 0x1.c715bc4524ccfp-4, -0x1.73e1ddaf1e2cep-4, 0x1.35f3d33aee134p-4, -0x1.e1d23b660caebp-5, 0x1.f6f31e8dc685ep-6 };
			static constexpr double fine[]   = { -0x1.5555555555431p-2, 0x1.9999999961c25p-3, -0x1.2492490b235c5p-3, 0x1.c71c670a74edap-4, -0x1.745bd4f5efd3p-4, 0x1.3afcb4d1e9a7cp-4, -0x1.1006285073e94p-4, 0x1.d242ff3671b94p-5, -0x1.64a2b9e3db82fp-5, 0x1.5aaf64dc5957ap-6 };
			// up to pi / 8 it is atan(y / x), past 3 pi / 8 it is pi / 2 - atan(x / y), and between pi / 4 + atan((y - x) / (y + x))
			const auto middle = L::less(x * L::set(0x1.a827999fcef32p-2), y), steep = L::less(x * L::set(0x1.3504f333f9de6p+1), y);
			const V t = (L::drop(steep, y) - L::keep(middle, x)) / (L::drop(steep, x) + L::keep(middle, y)), z = t * t;
			const V from = L::keep(middle, L::set(0x1.921fb54442d18p-1)) + L::keep(steep, L::set(0x1.921fb54442d18p-1));
			return from + L::fma(t * z, polynomial(z, coarse, quick, fine), t);
		}
		POSIT_KERNEL V atan(V x) noexcept { return L::copysign(angle(L::abs(x), L::set(1.0)), x); }

		// asin(t) for t <= 1/2, with z = t^2
		POSIT_KERNEL V small_asin(V t, V z) noexcept {
			static constexpr double coarse[] = { 0x1.5555abe044bf6p-3, 0x1.3305c74d2d7d8p-4, 0x1.74747c84a9c1fp-5, 0x1.8a268f0b96cb8p-6, 0x1.5c995d8fa6315p-5 };
			static constexpr double quick[]  = { 0x1.55555555d6702p-3, 0x1.33333258e1dcbp-4, 0x1.6db74832c36c7p-5, 0x1.f1ae6fa288332p-6, 0x1.700f1dd41a1d4p-6, 0x1.0e70267df54c3p-6, 0x1.306ab2bb6e3ep-6, -0x1.7859f4eaf97c5p-9, 0x1.06b28cc99deccp-5 };
			static constexpr double fine[]   = { 0x1.5555555555f4ap-3, 0x1.33333331a115dp-4, 0x1.6db6dc9a8e03cp-5, 0x1.f1c6b462eacd3p-6, 0x1.6e95a2879c48p-6, 0x1.1bb8d605ec73fp-6, 0x1.d4d20eccf59dap-7, 0x1.34d09eaa55828p-7, 0x1.2a4230a9167fap-6, -0x1.80d17b3872f3bp-7, 0x1.032250df26626p-5 };
			return L::fma(t * z, polynomial(z, coarse, quick, fine), t);
		}
		// past 1/2 from the other end: asin(a) = pi / 2 - 2 asin(sqrt((1 - a) / 2)). The root is NaN past 1
		POSIT_KERNEL V asin(V x) noexcept {
			const V a = L::abs(x);
			const auto far = L::less(L::set(0.5), a);
			const V z = L::select(far, L::fnma(a, L::set(0.5), L::set(0.5)), a * a);
			const V y = small_asin(L::select(far, L::sqrt(z), a), z);
			return L::copysign(L::select(far, L::fnma(y, L::set(2.0), L::set(0x1.921fb54442d18p+0)), y), x);
		}
		POSIT_KERNEL V acos(V x) noexcept {
			const V a = L::abs(x);
			const auto far = L::less(L::set(0.5), a);
			const V z = L::select(far, L::fnma(a, L::set(0.5), L::set(0.5)), a * a);
			const V y = L::copysign(small_asin(L::select(far, L::sqrt(z), a), z), x);
			const auto negative = L::less(x, L::set(0.0));
			return L::select(far, L::select(negative, L::fma(y, L::set(2.0), L::set(0x1.921fb54442d18p+1)), y + y), L::set(0x1.921fb54442d18p+0) - y);
		}

		/////////////////////////////////////////////////////////////////////////////////
		// exact ones. Ties go away from zero: the sum with the number just below 1/2 reaches the next integer from 1/2 on

		POSIT_KERNEL V round(V x) noexcept { return L::trunc(x + L::copysign(L::set(floats ? 0x1.fffffep-2 : 0x1.fffffffffffffp-2), x)); }

		/////////////////////////////////////////////////////////////////////////////////
		// functions of two numbers

		POSIT_KERNEL V atan2(V y, V x) noexcept {
			const V a = angle(L::abs(y), L::abs(x));
			return L::copysign(L::select(L::less(x, L::set(0.0)), L::set(0x1.921fb54442d18p+1) - a, a), y);
		}
		POSIT_KERNEL V hypot(V x, V y) noexcept { return L::sqrt(L::fma(x, x, y * y)); }

		// for x > 0. y log2(x) is at most 2^9 before exp2 holds it back, and so often counts the error of the logarithm. No
		// fine kernel comes from this: that would take a logarithm with more bits than a double
		POSIT_KERNEL V pow(V x, V y) noexcept {
			static_assert(level != precision::fine);
			using logarithms = kernels<L, (level == precision::coarse) ? precision::quick : precision::fine>;
			return exp2(y * logarithms::log2(x));
		}

		template<function f>
		POSIT_KERNEL V of(V x) noexcept {
			if constexpr      (f == function::exp)   return exp(x);
			else if constexpr (f == function::exp2)  return exp2(x);
			else if constexpr (f == function::exp10) return exp10(x);
			else if constexpr (f == function::expm1) return expm1(x);
			else if constexpr (f == function::log)   return log(x);
			else if constexpr (f == function::log2)  return log2(x);
			else if constexpr (f == function::log10) return log10(x);
			else if constexpr (f == function::log1p) return log1p(x);
			else if constexpr (f == function::sin)   return sin(x);
			else if constexpr (f == function::cos)   return cos(x);
			else if constexpr (f == function::tan)   return tan(x);
			else if constexpr (f == function::cot)   return cot(x);
			else if constexpr (f == function::sec)   return sec(x);
			else if constexpr (f == function::csc)   return csc(x);
			else if constexpr (f == function::asin)  return asin(x);
			else if constexpr (f == function::acos)  return acos(x);
			else if constexpr (f == function::atan)  return atan(x);
			else if constexpr (f == function::sinh)  return sinh(x);
			else if constexpr (f == function::cosh)  return cosh(x);
			else if constexpr (f == function::tanh)  return tanh(x);
			else if constexpr (f == function::asinh) return asinh(x);
			else if constexpr (f == function::acosh) return acosh(x);
			else if constexpr (f == function::atanh) return atanh(x);
			else if constexpr (f == function::floor) return L::floor(x);
			else if constexpr (f == function::ceil)  return L::ceil(x);
			else if constexpr (f == function::trunc) return L::trunc(x);
			else { static_assert(f == function::round); return round(x); }
		}
		template<function f>
		POSIT_KERNEL V of(V x, V y) noexcept {
			if constexpr      (f == function::atan2) return atan2(x, y);
			else if constexpr (f == function::hypot) return hypot(x, y);
			else { static_assert(f == function::pow); return pow(x, y); }
		}
	};

}}}} // namespace sw::universal::posit_functions
