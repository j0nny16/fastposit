#pragma once
// native_functions.hpp: mathematical functions of posits of up to 32 bits, on the doubles of the processor
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// The functions of the posit math library are correctly rounded. evaluate.hpp computes them so, with the C library and
// efloat. This file gives the same results sooner:
//
//   up to 10 bits  All results of a function are a table of at most 1024 encodings. The first use of the function fills
//                  it with evaluate.hpp's results.
//   more bits      A kernel approximates the function value and knows how far off it can be. When both ends of that
//                  interval round to the same posit, so does the function value: rounding is monotonic. Up to 16 bits a
//                  kernel with 24 correct bits leaves less than one argument in a thousand open, and beyond one with 40
//                  bits. A kernel with 46 bits comes next, and evaluate.hpp for the rest, about one in 2^18, and for
//                  everything special.
//
// So no result depends on how good a kernel is on average, only on its bound. The kernels are in kernels.hpp, once for
// this file and for the vectors of batch/functions.hpp.
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <universal/number/posit/posit_native.hpp>

// POSIT_FUNCTION_TABLE_BITS: up to so many bits the functions of one posit are tables
#if !defined(POSIT_FUNCTION_TABLE_BITS)
#define POSIT_FUNCTION_TABLE_BITS 10
#endif

namespace sw { namespace universal { namespace posit_functions {

	using posit_native::code;
	using posit_native::word;

	enum class function {
		exp, exp2, exp10, expm1, log, log2, log10, log1p, sin, cos, tan, cot, sec, csc, asin, acos, atan, sinh, cosh, tanh, asinh, acosh, atanh,
		atan2, hypot, pow,          // of two numbers
		floor, ceil, trunc, round   // exact, for arrays
	};

	// How close a kernel comes to a function value: within 2^-correct_bits of it, relative. Single is for floats, whose
	// kernels are in batch/functions.hpp only.
	//
	// These bounds are measured. Against long double, the largest error for any argument of posit<32, 2> is 2^-40.63 with
	// the quick kernels and 2^-47.75 with the fine ones, and for any two of posit<16, 1> or <16, 2> 2^-24.81 with the coarse
	// ones. Ten million arguments for each function, with up to 30 significant bits, over all magnitudes and close to where
	// a kernel is at its worst, gave nothing larger, with gcc and clang, with and without fused products. So an error could
	// be half as large again without a wrong result
	enum class precision { single, coarse, quick, fine };
	template<precision level> inline constexpr int correct_bits = (level == precision::coarse) ? 24 : (level == precision::quick) ? 40 : 46;
	template<int bits> inline constexpr double tolerance = 1.0 / double(word(1) << bits);

	// the kernel to begin with
	template<unsigned nbits> inline constexpr precision first = (nbits <= 16u) ? precision::coarse : precision::quick;

	// Up to so many bits all results of a function are a table. 16 is possible: 128 kB for each function that a program
	// uses, and a call is one load
	static_assert(POSIT_FUNCTION_TABLE_BITS <= 16);
	template<unsigned nbits> inline constexpr bool tables = nbits <= POSIT_FUNCTION_TABLE_BITS;

	/////////////////////////////////////////////////////////////////////////////////
	// one double

	// 2^(j / 64), rounded to nearest
	inline constexpr double roots_of_two[64] = {
		0x1p+0, 0x1.02c9a3e778061p+0, 0x1.059b0d3158574p+0, 0x1.0874518759bc8p+0, 0x1.0b5586cf9890fp+0, 0x1.0e3ec32d3d1a2p+0, 0x1.11301d0125b51p+0, 0x1.1429aaea92dep+0,
		0x1.172b83c7d517bp+0, 0x1.1a35beb6fcb75p+0, 0x1.1d4873168b9aap+0, 0x1.2063b88628cd6p+0, 0x1.2387a6e756238p+0, 0x1.26b4565e27cddp+0, 0x1.29e9df51fdee1p+0, 0x1.2d285a6e4030bp+0,
		0x1.306fe0a31b715p+0, 0x1.33c08b26416ffp+0, 0x1.371a7373aa9cbp+0, 0x1.3a7db34e59ff7p+0, 0x1.3dea64c123422p+0, 0x1.4160a21f72e2ap+0, 0x1.44e086061892dp+0, 0x1.486a2b5c13cdp+0,
		0x1.4bfdad5362a27p+0, 0x1.4f9b2769d2ca7p+0, 0x1.5342b569d4f82p+0, 0x1.56f4736b527dap+0, 0x1.5ab07dd485429p+0, 0x1.5e76f15ad2148p+0, 0x1.6247eb03a5585p+0, 0x1.6623882552225p+0,
		0x1.6a09e667f3bcdp+0, 0x1.6dfb23c651a2fp+0, 0x1.71f75e8ec5f74p+0, 0x1.75feb564267c9p+0, 0x1.7a11473eb0187p+0, 0x1.7e2f336cf4e62p+0, 0x1.82589994cce13p+0, 0x1.868d99b4492edp+0,
		0x1.8ace5422aa0dbp+0, 0x1.8f1ae99157736p+0, 0x1.93737b0cdc5e5p+0, 0x1.97d829fde4e5p+0, 0x1.9c49182a3f09p+0, 0x1.a0c667b5de565p+0, 0x1.a5503b23e255dp+0, 0x1.a9e6b5579fdbfp+0,
		0x1.ae89f995ad3adp+0, 0x1.b33a2b84f15fbp+0, 0x1.b7f76f2fb5e47p+0, 0x1.bcc1e904bc1d2p+0, 0x1.c199bdd85529cp+0, 0x1.c67f12e57d14bp+0, 0x1.cb720dcef9069p+0, 0x1.d072d4a07897cp+0,
		0x1.d5818dcfba487p+0, 0x1.da9e603db3285p+0, 0x1.dfc97337b9b5fp+0, 0x1.e502ee78b3ff6p+0, 0x1.ea4afa2a490dap+0, 0x1.efa1bee615a27p+0, 0x1.f50765b6e454p+0, 0x1.fa7c1819e90d8p+0
	};
	// their bits, less those that j itself adds in power() below: so one addition serves j and the exponent
	struct power_table {
		word lessened[64];
		constexpr power_table() noexcept : lessened{} { for (word j = 0; j < 64u; ++j) lessened[j] = std::bit_cast<word>(roots_of_two[j]) - (j << 46); }
	};
	inline constexpr power_table powers_of_two{};

	// The mantissa m of a number, between 0.6875 and 1.375, is in one of 128 intervals of equal length up to 1, and of
	// twice that above. For each the inverse of a number c inside, short enough for an exact product with a posit, and
	// log(c), rounded to nearest: |m / c - 1| < 2^-7.9. Next to 1, c is 1
	struct reciprocal { double inverse, logarithm; };
	inline constexpr reciprocal reciprocals[128] = {
		{ 0x1.734p+0, -0x1.7c9e7703f8cfap-2 }, { 0x1.714p+0, -0x1.77166c744025ap-2 }, { 0x1.6f2p+0, -0x1.712d738157b5dp-2 }, { 0x1.6d2p+0, -0x1.6b9574b0f8913p-2 },
		{ 0x1.6b2p+0, -0x1.65f59852cebb6p-2 }, { 0x1.692p+0, -0x1.604dc828f9fa8p-2 }, { 0x1.672p+0, -0x1.5a9ded96bc65p-2 }, { 0x1.652p+0, -0x1.54e5f19e5bde4p-2 },
		{ 0x1.634p+0, -0x1.4f81fe4763dp-2 }, { 0x1.614p+0, -0x1.49b9feb7c176bp-2 }, { 0x1.5f6p+0, -0x1.4446dddb9775ep-2 }, { 0x1.5d8p+0, -0x1.3ecc460ef5f5p-2 },
		{ 0x1.5bap+0, -0x1.394a22c2c68afp-2 }, { 0x1.59ep+0, -0x1.341f20bffcc36p-2 }, { 0x1.58p+0, -0x1.2e8e2bae11d31p-2 }, { 0x1.564p+0, -0x1.29552f81ff523p-2 },
		{ 0x1.548p+0, -0x1.241558bfd1404p-2 }, { 0x1.52ap+0, -0x1.1e6dd5557e7acp-2 }, { 0x1.51p+0, -0x1.1980d2dd4236fp-2 }, { 0x1.4f4p+0, -0x1.142bfeb9a0474p-2 },
		{ 0x1.4d8p+0, -0x1.0ed005f657da4p-2 }, { 0x1.4bep+0, -0x1.09cf9680fea1fp-2 }, { 0x1.4a2p+0, -0x1.0465a08154ffap-2 }, { 0x1.488p+0, -0x1.feb0233e607ccp-3 },
		{ 0x1.46ep+0, -0x1.f488311d1b493p-3 }, { 0x1.454p+0, -0x1.ea5349e23ac0ep-3 }, { 0x1.43ap+0, -0x1.e0114c533197fp-3 }, { 0x1.42p+0, -0x1.d5c216b4fbb91p-3 },
		{ 0x1.408p+0, -0x1.cc320c0176502p-3 }, { 0x1.3eep+0, -0x1.c1c909e2d7bd1p-3 }, { 0x1.3d6p+0, -0x1.b820f2fc7e508p-3 }, { 0x1.3bep+0, -0x1.ae6d25f27432cp-3 },
		{ 0x1.3a6p+0, -0x1.a4ad8639d545dp-3 }, { 0x1.38ep+0, -0x1.9ae1f6dee5b79p-3 }, { 0x1.376p+0, -0x1.910a5a830e0f4p-3 }, { 0x1.35ep+0, -0x1.8726935acac62p-3 },
		{ 0x1.346p+0, -0x1.7d36832b8f0e3p-3 }, { 0x1.33p+0, -0x1.740f8f54037a5p-3 }, { 0x1.318p+0, -0x1.6a079d0f7aad2p-3 }, { 0x1.302p+0, -0x1.60ca8fe8858afp-3 },
		{ 0x1.2ecp+0, -0x1.5782cb309162ep-3 }, { 0x1.2d6p+0, -0x1.4e3035ed4f533p-3 }, { 0x1.2bep+0, -0x1.43f837179ea96p-3 }, { 0x1.2aap+0, -0x1.3b6a34236e055p-3 },
		{ 0x1.294p+0, -0x1.31f693eb19966p-3 }, { 0x1.27ep+0, -0x1.2877bbc0b6ba6p-3 }, { 0x1.268p+0, -0x1.1eed90e2dc2c3p-3 }, { 0x1.254p+0, -0x1.16377fb124192p-3 },
		{ 0x1.23ep+0, -0x1.0c976b47bd8b8p-3 }, { 0x1.22ap+0, -0x1.03cd40a51ac0dp-3 }, { 0x1.216p+0, -0x1.f5f2c61e80efbp-4 }, { 0x1.202p+0, -0x1.e4377a0da49b7p-4 },
		{ 0x1.1ecp+0, -0x1.d09f72b4c4824p-4 }, { 0x1.1d8p+0, -0x1.beba818146765p-4 }, { 0x1.1c6p+0, -0x1.ae8e7a104ebc8p-4 }, { 0x1.1b2p+0, -0x1.9c83311a52e69p-4 },
		{ 0x1.19ep+0, -0x1.8a6377a915c29p-4 }, { 0x1.18ap+0, -0x1.782f1f39baf2ap-4 }, { 0x1.178p+0, -0x1.67bb0726ec0fcp-4 }, { 0x1.164p+0, -0x1.555efe40b50b5p-4 },
		{ 0x1.152p+0, -0x1.44c6dfb9b7606p-4 }, { 0x1.14p+0, -0x1.341d7961bd1d1p-4 }, { 0x1.12cp+0, -0x1.2185b3b75a1cep-4 }, { 0x1.11ap+0, -0x1.10b75afd660c6p-4 },
		{ 0x1.108p+0, -0x1.ffae9119b9303p-5 }, { 0x1.0f6p+0, -0x1.ddcaadb46ef1bp-5 }, { 0x1.0e4p+0, -0x1.bbc2bfc44f417p-5 }, { 0x1.0d2p+0, -0x1.99967a4f2b1c8p-5 },
		{ 0x1.0cp+0, -0x1.77458f632dcfcp-5 }, { 0x1.0bp+0, -0x1.58a5bafc8e4d5p-5 }, { 0x1.09ep+0, -0x1.360ebf5d83765p-5 }, { 0x1.08cp+0, -0x1.13523785971f3p-5 },
		{ 0x1.07cp+0, -0x1.e8a3ee30cdcacp-6 }, { 0x1.06ap+0, -0x1.a29b453fcb6eep-6 }, { 0x1.05ap+0, -0x1.641a176270d6fp-6 }, { 0x1.04ap+0, -0x1.255ba259f78e4p-6 },
		{ 0x1.038p+0, -0x1.bcf712c74384cp-7 }, { 0x1.028p+0, -0x1.3e7295d25a7d9p-7 }, { 0x1.018p+0, -0x1.7ee11ebd82e94p-8 }, { 0x1p+0, 0 },
		{ 0x1p+0, 0 }, { 0x1.fap-1, 0x1.82448a388a2aap-7 }, { 0x1.f64p-1, 0x1.3b024b78c5669p-6 }, { 0x1.f24p-1, 0x1.be0422fcd68f6p-6 },
		{ 0x1.ee8p-1, 0x1.1ce5a62bc353ap-5 }, { 0x1.ebp-1, 0x1.5715c4c03ceefp-5 }, { 0x1.e74p-1, 0x1.95e430f8ce45ep-5 }, { 0x1.e3cp-1, 0x1.d0f2c1dda671cp-5 },
		{ 0x1.ep-1, 0x1.08598b59e3a07p-4 }, { 0x1.dccp-1, 0x1.242d6c1a58a5cp-4 }, { 0x1.d94p-1, 0x1.425bce84749b3p-4 }, { 0x1.d5cp-1, 0x1.60c38ba79945dp-4 },
		{ 0x1.d28p-1, 0x1.7d33687c293c9p-4 }, { 0x1.cf4p-1, 0x1.99d62a65eb96fp-4 }, { 0x1.ccp-1, 0x1.b6ac88dad5b1cp-4 }, { 0x1.c8cp-1, 0x1.d3b73f37e1f9bp-4 },
		{ 0x1.c58p-1, 0x1.f0f70cdd992e3p-4 }, { 0x1.c28p-1, 0x1.06135354d4b18p-3 }, { 0x1.bf4p-1, 0x1.14e75b489fffp-3 }, { 0x1.bc4p-1, 0x1.22aff2ddbd971p-3 },
		{ 0x1.b94p-1, 0x1.3090733ce39fap-3 }, { 0x1.b64p-1, 0x1.3e892fe9956dbp-3 }, { 0x1.b38p-1, 0x1.4b6d6fefe22a4p-3 }, { 0x1.b08p-1, 0x1.59958ff1d52f1p-3 },
		{ 0x1.adcp-1, 0x1.66a5d42a3ad34p-3 }, { 0x1.abp-1, 0x1.73cb9074fd14dp-3 }, { 0x1.a84p-1, 0x1.81070bd7b9008p-3 }, { 0x1.a58p-1, 0x1.8e588ebac2dbfp-3 },
		{ 0x1.a2cp-1, 0x1.9bc062f26fc3ap-3 }, { 0x1.ap-1, 0x1.a93ed3c8ad9e3p-3 }, { 0x1.9d8p-1, 0x1.b5971a213acdbp-3 }, { 0x1.9bp-1, 0x1.c2028ab17f9b4p-3 },
		{ 0x1.984p-1, 0x1.cfc25714bdcfep-3 }, { 0x1.95cp-1, 0x1.dc56cae452f5ap-3 }, { 0x1.934p-1, 0x1.e8ff2622babc7p-3 }, { 0x1.90cp-1, 0x1.f5bba83060a0ep-3 },
		{ 0x1.8e8p-1, 0x1.00a1c6adda473p-2 }, { 0x1.8cp-1, 0x1.07138604d5862p-2 }, { 0x1.898p-1, 0x1.0d8fb813eb1efp-2 }, { 0x1.874p-1, 0x1.136ef02e8290cp-2 },
		{ 0x1.85p-1, 0x1.1956d3b9bc2fap-2 }, { 0x1.82cp-1, 0x1.1f477c75732dbp-2 }, { 0x1.808p-1, 0x1.25410494e56c7p-2 }, { 0x1.7e4p-1, 0x1.2b4386c168f0cp-2 },
		{ 0x1.7cp-1, 0x1.314f1e1d35ce4p-2 }, { 0x1.79cp-1, 0x1.3763e64645463p-2 }, { 0x1.778p-1, 0x1.3d81fb5946dbap-2 }, { 0x1.758p-1, 0x1.42f9f3ff62642p-2 }
	};

	struct one_double {
		using V = double;
		static constexpr bool   array  = false;
		static constexpr int    steps  = 64;
		static constexpr bool   tables = true;
		static constexpr double nan    = std::bit_cast<double>(posit_native::quiet_nan);

		POSIT_NATIVE_INLINE static word   bits(double x) noexcept { return std::bit_cast<word>(x); }
		POSIT_NATIVE_INLINE static double number(word b) noexcept { return std::bit_cast<double>(b); }

		POSIT_NATIVE_INLINE static V set(double c) noexcept { return c; }
		POSIT_NATIVE_INLINE static V fma(V a, V b, V c) noexcept {
			if constexpr (posit_native::fused_multiply_add) return std::fma(a, b, c);
			else return a * b + c;
		}
		POSIT_NATIVE_INLINE static V fnma(V a, V b, V c) noexcept {
			if constexpr (posit_native::fused_multiply_add) return std::fma(-a, b, c);
			else return c - a * b;
		}
		POSIT_NATIVE_INLINE static V sqrt(V a) noexcept { return posit_native::root(a); }
		POSIT_NATIVE_INLINE static V abs(V a) noexcept { return std::fabs(a); }
		POSIT_NATIVE_INLINE static V min(V a, V b) noexcept { return (a < b) ? a : b; }
		POSIT_NATIVE_INLINE static V max(V a, V b) noexcept { return (a > b) ? a : b; }
		POSIT_NATIVE_INLINE static V copysign(V a, V b) noexcept { return std::copysign(a, b); }
		POSIT_NATIVE_INLINE static bool less(V a, V b) noexcept { return a < b; }
		POSIT_NATIVE_INLINE static V select(bool mask, V a, V b) noexcept { return mask ? a : b; }
		POSIT_NATIVE_INLINE static V keep(bool mask, V a) noexcept { return mask ? a : 0.0; }
		POSIT_NATIVE_INLINE static V drop(bool mask, V a) noexcept { return mask ? 0.0 : a; }
		POSIT_NATIVE_INLINE static V if_less(V a, V b, V y) noexcept { return (a < b) ? y : nan; }
		POSIT_NATIVE_INLINE static V flip_odd(V x, V k) noexcept { return number(bits(x) ^ (bits(k) << 63)); }
		POSIT_NATIVE_INLINE static void swap_odd(V& a, V& b, V k) noexcept {
			const bool odd = (bits(k) & 1u) != 0u;
			const double c = a;
			a = odd ? b : a;
			b = odd ? c : b;
		}

		POSIT_NATIVE_INLINE static V power(V k) noexcept {
			const word b = bits(k);
			return number(powers_of_two.lessened[b & 63u] + (b << 46));
		}
		POSIT_NATIVE_INLINE static V split(V x, V& e, V& m, V& inverse, V& logarithm) noexcept {
			constexpr word lowest = word(0x3FE6) << 48;                      // 0.6875
			const word b = bits(x), from = b - lowest, exponent = from & (word(0xFFF) << 52);
			const reciprocal& r = reciprocals[(from >> 45) & 127u];
			e         = double(std::int64_t(from) >> 52);
			m         = number(b - exponent);
			inverse   = r.inverse;
			logarithm = r.logarithm;
			return number((word(1023) << 52) - exponent);
		}
	};

#define POSIT_KERNEL POSIT_NATIVE_INLINE static
#define POSIT_KERNEL_NAMESPACE scalar
}}}
#include <universal/number/posit/math/kernels.hpp>
#undef POSIT_KERNEL
#undef POSIT_KERNEL_NAMESPACE
namespace sw { namespace universal { namespace posit_functions {

	// the posit next to all numbers within 2^-bits |y| of y, if there is one: not for NaN and numbers beyond 2^969
	template<int bits, unsigned nbits, unsigned es>
	POSIT_NATIVE_INLINE bool decided(double y, code& c) noexcept {
		const double addend = posit_native::addend_of(posit_native::rounding<nbits, es>.addend, y);
		const double above  = one_double::fma(y, 1.0 + tolerance<bits>, addend);
		const double below  = one_double::fma(y, 1.0 - tolerance<bits>, addend);
		c = posit_native::encoding_in<nbits>(above);
		return above == below;
	}

	template<function f, precision level, typename... Number>
	POSIT_NATIVE_INLINE double approximate(Number... x) noexcept { return scalar::kernels<one_double, level>::template of<f>(x...); }

	// what the first kernel leaves open. General computes the function for any argument
	template<function f, typename General, typename Posit, typename... Posits>
	POSIT_NATIVE_COLD Posit complete(Posit x, Posits... y) {
		constexpr unsigned nbits = Posit::nbits, es = Posit::es;
		code c = 0;
		if (!decided<correct_bits<precision::fine>, nbits, es>(approximate<f, precision::fine>(posit_native::to_double<nbits, es>(x.code()), posit_native::to_double<nbits, es>(y.code())...), c)) return General{}(x, y...);
		Posit r;
		return r.setbits(c);
	}
	// The largest and the smallest posits read as NaN, which no kernel decides
	template<function f, typename General, typename Posit, typename... Posits>
	POSIT_NATIVE_INLINE Posit compute(Posit x, Posits... y) {
		constexpr unsigned nbits = Posit::nbits, es = Posit::es;
		constexpr precision level = first<nbits>;
		code c = 0;
		if (!decided<correct_bits<level>, nbits, es>(approximate<f, level>(posit_native::read<nbits, es>(x.code()), posit_native::read<nbits, es>(y.code())...), c)) [[unlikely]]
			return complete<f, General>(x, y...);
		Posit r;
		return r.setbits(c);
	}

	// all results of a function
	template<typename Posit, typename General>
	struct result_table {
		std::conditional_t<(Posit::nbits <= 8u), std::uint8_t, std::uint16_t> result[std::size_t(1) << Posit::nbits];
		result_table() {
			for (code c = 0; c <= posit_native::mask<Posit::nbits>; ++c) {
				Posit x;
				x.setbits(c);
				result[c] = static_cast<std::remove_extent_t<decltype(result)>>(General{}(x).code());
			}
		}
	};
	// The table, filled by the first call. Compilers ask once per function or loop, as with posit_native::results. They must
	// not find out which address they get: clang would use it without the call, and nobody would fill the table
	template<typename Posit, typename General>
	POSIT_NATIVE_CONSTANT const auto* results() noexcept {
		static const result_table<Posit, General> table;
		const auto* address = table.result;
#if defined(__GNUC__) || defined(__clang__)
		__asm__("" : "+r"(address));
#endif
		return address;
	}
	template<typename Posit, typename General>
	POSIT_NATIVE_INLINE Posit tabulated(Posit x, General) noexcept {
		Posit r;
		return r.setbits(results<Posit, General>()[x.code()]);
	}

	// In what follows General is a function object without members that computes the function for any argument, NaR
	// included. It gives all results where the processor's numbers do not serve

	/// general(x), or its place in a table
	template<typename Posit, typename General>
	POSIT_NATIVE_INLINE Posit remembered(Posit x, General general) {
		if constexpr (posit_native::supported<Posit::nbits, Posit::es> && tables<Posit::nbits>) return tabulated(x, general);
		else return general(x);
	}

	/// f(x), or f of two numbers
	template<function f, typename Posit, typename General>
	POSIT_NATIVE_INLINE Posit evaluate(Posit x, General general) {
		if constexpr (!posit_native::supported<Posit::nbits, Posit::es>) return general(x);
		else if constexpr (tables<Posit::nbits>) return tabulated(x, general);
		else return compute<f, General>(x);
	}
	template<function f, typename Posit, typename General>
	POSIT_NATIVE_INLINE Posit evaluate(Posit x, Posit y, General general) {
		if constexpr (!posit_native::supported<Posit::nbits, Posit::es>) return general(x, y);
		else return compute<f, General>(x, y);
	}

	template<typename General, typename Posit, typename Exponent>
	POSIT_NATIVE_COLD Posit complete_power(Posit x, Exponent y) { return General{}(x, y); }

	// x^y to first<nbits>, or NaN. For x < 0 only an integer y gives a real number, and its last bit the sign
	template<precision level, typename Exponent>
	POSIT_NATIVE_INLINE double approximate_power(double x, Exponent y) noexcept {
		const double w = static_cast<double>(y);
		word sign = 0;
		if constexpr (std::is_same_v<Exponent, int>) sign = one_double::bits(x) & (word(y & 1) << 63);
		else if (x < 0.0) {
			if (!(std::fabs(w) < 0x1p52)) [[unlikely]] return one_double::nan;
			const std::int64_t n = std::int64_t(w);
			if (double(n) != w) return one_double::nan;
			sign = word(n) << 63;
		}
		return one_double::number(one_double::bits(approximate<function::pow, level>(std::fabs(x), w)) ^ sign);
	}

	/// x^y for a posit, an int or a double y
	template<typename Posit, typename Exponent, typename General>
	POSIT_NATIVE_INLINE Posit power(Posit x, Exponent y, General general) {
		constexpr unsigned nbits = Posit::nbits, es = Posit::es;
		if constexpr (!posit_native::supported<nbits, es>) return general(x, y);
		else {
			constexpr precision level = first<nbits>;
			const double v = posit_native::to_double<nbits, es>(x.code());
			double s;
			if constexpr (std::is_same_v<Exponent, Posit>) s = approximate_power<level>(v, posit_native::to_double<nbits, es>(y.code()));
			else s = approximate_power<level>(v, y);
			code c = 0;
			if (!decided<correct_bits<level>, nbits, es>(s, c)) [[unlikely]] return complete_power<General>(x, y);
			Posit r;
			return r.setbits(c);
		}
	}

	/////////////////////////////////////////////////////////////////////////////////
	// exact functions

	// a double that is a posit, as an encoding
	template<unsigned nbits, unsigned es>
	POSIT_NATIVE_INLINE code encoding_of(double x) noexcept { return posit_native::encoding_in<nbits>(posit_native::rounded<nbits, es>(x)); }

	// From here on all posits of up to 32 bits are integers, and smaller numbers fit an integer of 64 bits
	inline constexpr double integers_from = 0x1p31;

	enum class direction { trunc, round, floor, ceil };

	// x of less than 2^62, rounded to an integer; round is away from zero at ties
	template<direction d>
	POSIT_NATIVE_INLINE double integer(double x) noexcept {
		const double t = double(std::int64_t(x));
		if constexpr (d == direction::trunc) return t;
		else if constexpr (d == direction::floor) return t - ((t > x) ? 1.0 : 0.0);
		else if constexpr (d == direction::ceil) return t + ((t < x) ? 1.0 : 0.0);
		else return t + double(std::int64_t((x - t) * 2.0));
	}

	/// x rounded to an integer
	template<direction d, typename Posit, typename General>
	POSIT_NATIVE_INLINE Posit to_integer(Posit x, General general) {
		constexpr unsigned nbits = Posit::nbits, es = Posit::es;
		if constexpr (!posit_native::supported<nbits, es>) return general(x);
		else if constexpr (tables<nbits>) return tabulated(x, general);
		else {
			const double v = posit_native::to_double<nbits, es>(x.code());
			if (!(std::fabs(v) < integers_from)) [[unlikely]] return x;       // NaR as well
			Posit r;
			return r.setbits(encoding_of<nbits, es>(integer<d>(v)));
		}
	}

	/// the same for the value of a posit, or NaN: the integers next to a posit are posits, so there is nothing to round
	template<direction d>
	POSIT_NATIVE_INLINE double to_integer(double x) noexcept { return (std::fabs(x) < integers_from) ? integer<d>(x) : x; }

	/// x without its integer part
	template<typename Posit, typename General>
	POSIT_NATIVE_INLINE Posit fraction(Posit x, General general) {
		constexpr unsigned nbits = Posit::nbits, es = Posit::es;
		if constexpr (!posit_native::supported<nbits, es>) return general(x);
		else if constexpr (tables<nbits>) return tabulated(x, general);
		else {
			const double v = posit_native::to_double<nbits, es>(x.code());
			if (!(std::fabs(v) < integers_from)) [[unlikely]] return x.isnar() ? x : Posit(0);
			Posit r;
			return r.setbits(encoding_of<nbits, es>(v - integer<direction::trunc>(v)));
		}
	}

	// What is left of |x| after all multiples of |y|. Quotients up to this are exact enough for one step: the integer
	// below is right, or one too large where |x| is just below a multiple. The product of the integer and |y| is a double,
	// and so is the rest: it has the last bit of one of the two and is not larger than both
	inline constexpr double one_step = 0x1p22;
	POSIT_NATIVE_INLINE double rest(double x, double y, double& n) noexcept {
		n = double(std::int64_t(x / y));
		const double r = one_double::fnma(n, y, x);
		const bool over = r < 0.0;
		n -= over ? 1.0 : 0.0;
		return r + (over ? y : 0.0);
	}
	// x - n y with the integer n below x / y in magnitude, or for nearest the one next to it, the even one at ties. NaN
	// where that takes more than one step
	template<bool nearest>
	POSIT_NATIVE_INLINE double exact_remainder(double x, double y) noexcept {
		const double a = std::fabs(x), b = std::fabs(y);
		if (!(a < b * one_step)) [[unlikely]] return one_double::nan;
		double n, r = rest(a, b, n);
		if constexpr (nearest) {
			const double twice = r + r;
			const bool odd = (std::int64_t(n) & 1) != 0;
			r -= (twice > b || (twice == b && odd)) ? b : 0.0;
		}
		return (x < 0.0) ? -r : r;
	}
	/// that number as a posit
	template<bool nearest, typename Posit, typename General>
	POSIT_NATIVE_INLINE Posit remainder(Posit x, Posit y, General general) {
		constexpr unsigned nbits = Posit::nbits, es = Posit::es;
		if constexpr (!posit_native::supported<nbits, es>) return general(x, y);
		else {
			const double r = exact_remainder<nearest>(posit_native::to_double<nbits, es>(x.code()), posit_native::to_double<nbits, es>(y.code()));
			if (r != r) [[unlikely]] return general(x, y);
			Posit z;
			return z.setbits(posit_native::encode<nbits, es>(r));
		}
	}

	/////////////////////////////////////////////////////////////////////////////////
	// functions from the values of posits to the values of posits, for unpacked.hpp: doubles, NaN for NaR. Nothing is
	// encoded between two operations. General is the function of posits here

	// Whether the posits with the exponent of y have fraction bits, or at least all exponent bits. They are a grid then, to
	// which adding and subtracting an addend rounds. Further out they are powers of two; zero is there as well
	template<unsigned nbits, unsigned es>
	POSIT_NATIVE_INLINE bool on_grid(double y) noexcept {
		constexpr word half = (nbits > 2u + es) ? word(nbits - 2u - es) << es : 0u;      // so many exponents below 1, and from 1 on
		return ((one_double::bits(y) >> 52) & 2047u) - (1023u - half) < 2u * half;
	}
	// decided() for the value of the posit instead of its encoding
	template<int bits, unsigned nbits, unsigned es>
	POSIT_NATIVE_INLINE bool decided_value(double y, double& r) noexcept {
		const double addend = posit_native::addend_of(posit_native::rounding<nbits, es>.addend, y);
		const double above  = one_double::fma(y, 1.0 + tolerance<bits>, addend);
		const double below  = one_double::fma(y, 1.0 - tolerance<bits>, addend);
		if (on_grid<nbits, es>(y)) [[likely]] r = above - addend;
		else r = posit_native::to_double<nbits, es>(posit_native::encoding_in<nbits>(above));
		return above == below;
	}
	template<typename Posit>
	POSIT_NATIVE_INLINE Posit posit_of(double x) noexcept {
		Posit p;
		return p.setbits(posit_native::encode<Posit::nbits, Posit::es>(x));
	}
	template<typename Posit, typename General, typename... Number>
	POSIT_NATIVE_COLD double complete_values(Number... x) {
		return posit_native::to_double<Posit::nbits, Posit::es>(General{}(posit_of<Posit>(x)...).code());
	}
	template<typename Posit, typename General, typename Exponent>
	POSIT_NATIVE_COLD double complete_power_values(double x, Exponent y) {
		return posit_native::to_double<Posit::nbits, Posit::es>(General{}(posit_of<Posit>(x), y).code());
	}

	/// f(x), or f of two values
	template<function f, typename Posit, typename General, typename... Number>
	POSIT_NATIVE_INLINE double evaluate_values(General general, double x, Number... y) {
		constexpr unsigned nbits = Posit::nbits, es = Posit::es;
		static_assert(posit_native::supported<nbits, es>);
		if constexpr (tables<nbits> && sizeof...(y) == 0u) return posit_native::to_double<nbits, es>(tabulated(posit_of<Posit>(x), general).code());
		else {
			constexpr precision level = first<nbits>;
			double r;
			if (decided_value<correct_bits<level>, nbits, es>(approximate<f, level>(x, y...), r)) [[likely]] return r;
			return complete_values<Posit, General>(x, y...);
		}
	}
	/// x^y for the value of a posit, or an int y. General takes a posit and y
	template<typename Posit, typename Exponent, typename General>
	POSIT_NATIVE_INLINE double power_values(General, double x, Exponent y) {
		constexpr unsigned nbits = Posit::nbits, es = Posit::es;
		static_assert(posit_native::supported<nbits, es>);
		constexpr precision level = first<nbits>;
		double r;
		if (decided_value<correct_bits<level>, nbits, es>(approximate_power<level>(x, y), r)) [[likely]] return r;
		return complete_power_values<Posit, General>(x, y);
	}
	/// what remainder() above returns
	template<bool nearest, typename Posit, typename General>
	POSIT_NATIVE_INLINE double remainder_values(General, double x, double y) {
		constexpr unsigned nbits = Posit::nbits, es = Posit::es;
		static_assert(posit_native::supported<nbits, es>);
		const double r = exact_remainder<nearest>(x, y);
		if (r != r) [[unlikely]] return complete_values<Posit, General>(x, y);
		if (on_grid<nbits, es>(r)) [[likely]] {
			const double addend = posit_native::addend_of(posit_native::rounding<nbits, es>.addend, r);
			return (r + addend) - addend;
		}
		return posit_native::to_double<nbits, es>(posit_native::encode<nbits, es>(r));
	}

}}} // namespace sw::universal::posit_functions
