#pragma once
// unpacked.hpp: posits that stay doubles from one operation to the next
//
// Copyright (C) 2017 Stillwater Supercomputing, Inc.
// SPDX-License-Identifier: MIT
//
// This file is part of the universal numbers project, which is released under an MIT Open Source license.
//
// An operation on posits reads two encodings, computes with doubles and writes an encoding, and the next operation
// reads that again. unpacked<posit<16, 1>> leaves out what is between two operations: it holds the value of the posit
// as a double. Every operation still rounds to a posit, so every result is the one that the posit would have had, bit
// for bit, NaR included. Only the size differs, 8 bytes instead of 2: data stays posits, the variables of a loop are
// unpacked.
//
//     using Posit = sw::universal::posit<16, 1>;
//     using Real  = sw::universal::unpacked<Posit>;
//     Real sum = 0;
//     for (const Posit& x : data) sum += Real(x) * Real(x);
//     Posit result = sum;
//
// Conversions between the two are exact in both directions. Up to 8 bits, where an operation is a lookup in a table of
// encodings, unpacked holds the encoding. Where the arithmetic on doubles does not serve a configuration, or where
// operations may throw, it holds the posit itself: the results are always the same.
#include <cmath>
#include <cstdint>
#include <limits>
#include <ostream>
#include <type_traits>
#include <universal/number/posit/posit.hpp>

// A cold function that leaves the registers of its caller alone: without it, the variables of a loop would live in memory
// for the sake of a call that hardly ever happens. clang has a calling convention for this. gcc looks which registers a
// function uses, if no other definition can replace it at link time. The functions must not call the standard library
#if defined(__clang__) && (defined(__x86_64__) || defined(__aarch64__))
#define POSIT_UNPACKED_COLD [[gnu::noinline, gnu::cold, gnu::flatten, clang::preserve_all]] inline
#elif defined(__GNUC__) && !defined(__clang__)
#define POSIT_UNPACKED_COLD [[gnu::noinline, gnu::cold, gnu::flatten]] static
#else
#define POSIT_UNPACKED_COLD POSIT_NATIVE_COLD
#endif

namespace sw { namespace universal {

namespace posit_unpacked {

	using posit_native::code;

	// what an unpacked posit holds
	enum class form { value, encoding, posit };

	template<unsigned nbits, unsigned es>
	inline constexpr form form_of = (!posit_native::supported<nbits, es> || POSIT_THROW_ARITHMETIC_EXCEPTION != 0) ? form::posit
	                              : posit_native::tabulated<nbits> ? form::encoding : form::value;

	/////////////////////////////////////////////////////////////////////////////////
	// rounding a double to the value of a posit

	// posit_native's number to add, by the 12 leading bits of a double: subtracted again, it leaves the value of the
	// nearest posit. NaN where posits are further apart than powers of two, and beyond the last one
	template<unsigned nbits, unsigned es>
	struct nearest_table {
		double addend[4096];

		constexpr nearest_table() noexcept : addend{} {
			for (int i = 0; i < 4096; ++i) {
				const int  exponent = i & 2047, k = (exponent - 1023) >> es;
				const bool even     = int(nbits) - 3 - int(es) >= (k ^ (k >> 31));     // the regime leaves room for all exponent bits
				addend[i] = (even || exponent == 0) ? posit_native::rounding<nbits, es>.addend[i] : std::bit_cast<double>(posit_native::quiet_nan);
			}
		}
	};
	template<unsigned nbits, unsigned es> inline constexpr nearest_table<nbits, es> nearest{};

	// a double where that table holds NaN, rounded. NaN for infinities and NaN
	template<unsigned nbits, unsigned es>
	POSIT_UNPACKED_COLD double nearest_power(double s) noexcept {
		return posit_native::value<nbits, es>(posit_native::encode<nbits, es>(s));
	}

	// the rare results that a double leaves open
	template<posit_native::operation op, unsigned nbits, unsigned es>
	POSIT_UNPACKED_COLD double nearest_result(double x, double y) noexcept {
		return posit_native::value<nbits, es>(posit_native::complete<op, nbits, es>(posit_native::encode<nbits, es>(x), posit_native::encode<nbits, es>(y)));
	}
	template<unsigned nbits, unsigned es>
	POSIT_UNPACKED_COLD double nearest_root(double x) noexcept {
		return posit_native::value<nbits, es>(posit_native::complete_sqrt<nbits, es>(posit_native::encode<nbits, es>(x)));
	}
	template<unsigned nbits, unsigned es>
	POSIT_UNPACKED_COLD double nearest_fma(double x, double y, double z) noexcept {
		return posit_native::value<nbits, es>(posit_native::complete_fma<nbits, es>(posit_native::encode<nbits, es>(x), posit_native::encode<nbits, es>(y), posit_native::encode<nbits, es>(z)));
	}

	template<unsigned nbits, unsigned es>
	POSIT_UNPACKED_COLD double nearest_fmma(double x, double y, double z, double w) noexcept {
		using namespace posit_native;
		return value<nbits, es>(complete_fmma<nbits, es>(encode<nbits, es>(x), encode<nbits, es>(y), encode<nbits, es>(z), encode<nbits, es>(w)));
	}

	/////////////////////////////////////////////////////////////////////////////////
	// arithmetic on each of the three forms

	template<unsigned nbits, unsigned es, typename bt, form = form_of<nbits, es>>
	struct arithmetic {   // values
		using storage = double;
		using Posit   = posit<nbits, es, bt>;
		static constexpr bool narrow = posit_native::narrow<nbits, es>;

		static constexpr storage from(const Posit& p) noexcept {
			if (std::is_constant_evaluated()) {
				const code c = p.code();
				return std::bit_cast<double>((c == 0u) ? 0u : (c == posit_native::nar<nbits>) ? posit_native::quiet_nan : posit_word::double_bits<nbits, es>(c));
			}
			return posit_native::to_double<nbits, es>(p.code());
		}
		POSIT_NATIVE_INLINE static Posit to(storage x) noexcept {
			Posit p;
			p.setbits(posit_native::encode<nbits, es>(x));
			return p;
		}
		POSIT_NATIVE_INLINE static double to_double(storage x) noexcept { return x + 0.0; }    // there is no -0

		POSIT_NATIVE_INLINE static double addend_of(double s) noexcept { return posit_native::addend_of(nearest<nbits, es>.addend, s); }

		POSIT_NATIVE_INLINE static storage add(storage x, storage y) noexcept {
			static_assert(narrow || posit_native::sums_round_once<nbits, es>());
			const double s = x + y, m = addend_of(s), r = (s + m) - m;
			if (r != r) [[unlikely]] return nearest_power<nbits, es>(s);
			return r;
		}
		POSIT_NATIVE_INLINE static storage sub(storage x, storage y) noexcept { return add(x, -y); }

		POSIT_NATIVE_INLINE static storage mul(storage x, storage y) noexcept {
			const double s = x * y, m = addend_of(s);
			if constexpr (narrow) {
				const double r = (s + m) - m;
				if (r != r) [[unlikely]] return nearest_power<nbits, es>(s);
				return r;
			}
			else if constexpr (posit_native::fused_multiply_add) {
				const double r = std::fma(x, y, m) - m;
				if (r != r) [[unlikely]] return nearest_result<posit_native::operation::mul, nbits, es>(x, y);
				return r;
			}
			else {
				const double r = (s + m) - m;
				if (!(std::fabs(s - r) < posit_native::half_step(m))) [[unlikely]] return nearest_result<posit_native::operation::mul, nbits, es>(x, y);
				return r;
			}
		}

		POSIT_NATIVE_INLINE static storage div(storage x, storage y) noexcept {
			const double s = x / y, m = addend_of(s), r = (s + m) - m;
			if constexpr (narrow) {
				if (r != r) [[unlikely]] return nearest_power<nbits, es>(s);
			}
			else if (!(std::fabs(s - r) < posit_native::half_step(m))) [[unlikely]] return nearest_result<posit_native::operation::div, nbits, es>(x, y);
			return r;
		}

		POSIT_NATIVE_INLINE static storage sqrt(storage x) noexcept {
			const double s = posit_native::root(x), m = addend_of(s), r = (s + m) - m;
			if constexpr (narrow) {
				if (r != r) [[unlikely]] return nearest_power<nbits, es>(s);
			}
			else if (!(std::fabs(s - r) < posit_native::half_step(m))) [[unlikely]] return nearest_root<nbits, es>(x);
			return r;
		}

		POSIT_NATIVE_INLINE static storage fma(storage x, storage y, storage z) noexcept {
			if constexpr (!posit_native::fused<nbits, es>) return from(universal::fma(to(x), to(y), to(z)));
			else if constexpr (posit_native::only_absorbed_terms_matter<nbits, es>) {
				const double p = x * y, s = p + z, m = addend_of(s), r = (s + m) - m;
				if ((r != r) | ((s == p) & (z != 0.0))) [[unlikely]] return nearest_fma<nbits, es>(x, y, z);
				return r;
			}
			else {
				const double s = narrow ? x * y + z : std::fma(x, y, z), m = addend_of(s), r = (s + m) - m;
				if (!(std::fabs(s - r) < posit_native::half_step(m))) [[unlikely]] return nearest_fma<nbits, es>(x, y, z);
				return r;
			}
		}
		// x y + z w, as in posit_native.hpp
		POSIT_NATIVE_INLINE static storage fmma(storage x, storage y, storage z, storage w) noexcept {
			if constexpr (!posit_native::fused<nbits, es>) return from(universal::fmma(to(x), to(y), to(z), to(w)));
			else {
				const double q = z * w, s = narrow ? x * y + q : std::fma(x, y, q), m = addend_of(s), r = (s + m) - m, half = posit_native::half_step(m);
				const double e = narrow ? 0.0 : (std::fabs(s) + std::fabs(q)) * (0x1p-53 * 1.0001);
				if (!((std::fabs(s - r) + e < half) & (8.0 * e < half))) [[unlikely]] return nearest_fmma<nbits, es>(x, y, z, w);
				return r;
			}
		}

		POSIT_NATIVE_INLINE static storage neg(storage x) noexcept { return -x; }
		POSIT_NATIVE_INLINE static storage abs(storage x) noexcept { return std::fabs(x); }
		POSIT_NATIVE_INLINE static bool isnar(storage x) noexcept { return x != x; }
		POSIT_NATIVE_INLINE static bool equal(storage x, storage y) noexcept { return (x == y) | ((x != x) & (y != y)); }
		POSIT_NATIVE_INLINE static bool less(storage x, storage y) noexcept { return (y == y) & !(x >= y); }      // NaR is less than every number
		// NaR if x or y is NaR
		POSIT_NATIVE_INLINE static storage min(storage x, storage y) noexcept { const double r = (x < y) ? x : y; return (x != x) ? x : r; }
		POSIT_NATIVE_INLINE static storage max(storage x, storage y) noexcept { const double r = (x > y) ? x : y; return (x != x) ? x : r; }
		POSIT_NATIVE_INLINE static storage copysign(storage x, storage y) noexcept { const double r = std::copysign(x, y + 0.0); return (y != y) ? y : r; }
	};

	template<unsigned nbits, unsigned es, typename bt>
	struct arithmetic<nbits, es, bt, form::encoding> {
		using storage = code;
		using Posit   = posit<nbits, es, bt>;
		static constexpr storage from(const Posit& p) noexcept { return p.code(); }
		POSIT_NATIVE_INLINE static Posit to(storage x) noexcept { Posit p; p.setbits(x); return p; }
		POSIT_NATIVE_INLINE static double to_double(storage x) noexcept { return posit_native::to_double<nbits, es>(x); }
		POSIT_NATIVE_INLINE static storage add(storage x, storage y) noexcept { return posit_native::add<nbits, es>(x, y); }
		POSIT_NATIVE_INLINE static storage sub(storage x, storage y) noexcept { return posit_native::sub<nbits, es>(x, y); }
		POSIT_NATIVE_INLINE static storage mul(storage x, storage y) noexcept { return posit_native::mul<nbits, es>(x, y); }
		POSIT_NATIVE_INLINE static storage div(storage x, storage y) noexcept { return posit_native::div<nbits, es>(x, y); }
		POSIT_NATIVE_INLINE static storage sqrt(storage x) noexcept { return posit_native::sqrt<nbits, es>(x); }
		POSIT_NATIVE_INLINE static storage fma(storage x, storage y, storage z) noexcept { return posit_native::fma<nbits, es>(x, y, z); }
		POSIT_NATIVE_INLINE static storage fmma(storage x, storage y, storage z, storage w) noexcept { return posit_native::fmma<nbits, es>(x, y, z, w); }
		POSIT_NATIVE_INLINE static storage neg(storage x) noexcept { return (0u - x) & posit_native::mask<nbits>; }
		POSIT_NATIVE_INLINE static std::int32_t extended(storage x) noexcept { return std::int32_t(x << (32u - nbits)); }
		POSIT_NATIVE_INLINE static storage abs(storage x) noexcept { return (extended(x) < 0) ? neg(x) : x; }
		POSIT_NATIVE_INLINE static bool isnar(storage x) noexcept { return x == posit_native::nar<nbits>; }
		POSIT_NATIVE_INLINE static bool equal(storage x, storage y) noexcept { return x == y; }
		POSIT_NATIVE_INLINE static bool less(storage x, storage y) noexcept { return extended(x) < extended(y); }
		POSIT_NATIVE_INLINE static storage min(storage x, storage y) noexcept { return universal::min(to(x), to(y)).code(); }
		POSIT_NATIVE_INLINE static storage max(storage x, storage y) noexcept { return universal::max(to(x), to(y)).code(); }
		POSIT_NATIVE_INLINE static storage copysign(storage x, storage y) noexcept { return universal::copysign(to(x), to(y)).code(); }
	};

	template<unsigned nbits, unsigned es, typename bt>
	struct arithmetic<nbits, es, bt, form::posit> {
		using storage = posit<nbits, es, bt>;
		using Posit   = storage;
		static constexpr storage from(const Posit& p) noexcept { return p; }
		static Posit to(const storage& x) noexcept { return x; }
		static double to_double(const storage& x) noexcept { return double(x); }
		static storage add(const storage& x, const storage& y) { return x + y; }
		static storage sub(const storage& x, const storage& y) { return x - y; }
		static storage mul(const storage& x, const storage& y) { return x * y; }
		static storage div(const storage& x, const storage& y) { return x / y; }
		static storage sqrt(const storage& x) { return universal::sqrt(x); }
		static storage fma(const storage& x, const storage& y, const storage& z) { return universal::fma(x, y, z); }
		static storage fmma(const storage& x, const storage& y, const storage& z, const storage& w) { return universal::fmma(x, y, z, w); }
		static storage neg(const storage& x) { return -x; }
		static storage abs(const storage& x) { return x.abs(); }
		static bool isnar(const storage& x) noexcept { return x.isnar(); }
		static bool equal(const storage& x, const storage& y) noexcept { return x == y; }
		static bool less(const storage& x, const storage& y) noexcept { return x < y; }
		static storage min(const storage& x, const storage& y) { return universal::min(x, y); }
		static storage max(const storage& x, const storage& y) { return universal::max(x, y); }
		static storage copysign(const storage& x, const storage& y) { return universal::copysign(x, y); }
	};

} // namespace posit_unpacked

///////////////////////////////////////////////////////////////////////////////
// the type

template<typename Posit> class unpacked;

template<unsigned _nbits, unsigned _es, typename bt>
class unpacked<posit<_nbits, _es, bt>> {
	using A = posit_unpacked::arithmetic<_nbits, _es, bt>;
	typename A::storage x;

	struct raw {};
	POSIT_NATIVE_INLINE unpacked(raw, const typename A::storage& value) noexcept : x(value) {}

	// The mathematical functions of values are in math/native_functions.hpp. They call the function of posits, general, for
	// the few arguments that a double does not decide. The other two forms always do
	static constexpr bool holds_value = posit_unpacked::form_of<_nbits, _es> == posit_unpacked::form::value;

	template<posit_functions::function f, typename General, typename... Unpacked>
	POSIT_NATIVE_INLINE static unpacked evaluate(General general, const Unpacked&... a) {
		if constexpr (!holds_value) return general(a.pack()...);
		else if constexpr (f == posit_functions::function::atan2) return unpacked(raw{}, posit_functions::evaluate_values<f, posit_type>(general, double(a)...));   // -0 would be another argument
		else return unpacked(raw{}, posit_functions::evaluate_values<f, posit_type>(general, a.x...));
	}
	template<typename Exponent>
	POSIT_NATIVE_INLINE static unpacked to_the_power(const unpacked& a, Exponent y) {
		const auto general = [](posit_type p, Exponent q) { return pow(p, q); };
		if constexpr (holds_value) return unpacked(raw{}, posit_functions::power_values<posit_type>(general, a.x, y));
		else return general(a.pack(), y);
	}
	template<posit_functions::direction d, typename General>
	POSIT_NATIVE_INLINE static unpacked to_integer(General general, const unpacked& a) {
		if constexpr (holds_value) return unpacked(raw{}, posit_functions::to_integer<d>(a.x));
		else return general(a.pack());
	}
	template<bool nearest, typename General>
	POSIT_NATIVE_INLINE static unpacked rest(General general, const unpacked& a, const unpacked& b) {
		if constexpr (holds_value) return unpacked(raw{}, posit_functions::remainder_values<nearest, posit_type>(general, a.x, b.x));
		else return general(a.pack(), b.pack());
	}
public:
	using posit_type = posit<_nbits, _es, bt>;
	static constexpr unsigned nbits = _nbits;
	static constexpr unsigned es    = _es;

	unpacked() = default;
	constexpr unpacked(const posit_type& p) noexcept : x(A::from(p)) {}
	constexpr unpacked(SpecificValue value) noexcept : x(A::from(posit_type(value))) {}
	// a native number, rounded like a posit constructed from it
	template<typename Native, std::enable_if_t<std::is_arithmetic_v<Native>, int> = 0>
	constexpr unpacked(Native value) noexcept : x(A::from(posit_type(value))) {}

	POSIT_NATIVE_INLINE operator posit_type() const noexcept { return A::to(x); }
	POSIT_NATIVE_INLINE posit_type pack() const noexcept { return A::to(x); }
	explicit operator double() const noexcept { return A::to_double(x); }
	template<typename Native, std::enable_if_t<std::is_arithmetic_v<Native> && !std::is_same_v<Native, double>, int> = 0>
	explicit operator Native() const noexcept { return Native(pack()); }

	POSIT_NATIVE_INLINE unpacked& operator+=(const unpacked& b) { x = A::add(x, b.x); return *this; }
	POSIT_NATIVE_INLINE unpacked& operator-=(const unpacked& b) { x = A::sub(x, b.x); return *this; }
	POSIT_NATIVE_INLINE unpacked& operator*=(const unpacked& b) { x = A::mul(x, b.x); return *this; }
	POSIT_NATIVE_INLINE unpacked& operator/=(const unpacked& b) { x = A::div(x, b.x); return *this; }

	POSIT_NATIVE_INLINE unpacked operator-() const { return unpacked(raw{}, A::neg(x)); }
	POSIT_NATIVE_INLINE unpacked operator+() const { return *this; }

	// the next encoding up and down
	unpacked& operator++() { posit_type p = pack(); return *this = ++p; }
	unpacked& operator--() { posit_type p = pack(); return *this = --p; }
	unpacked operator++(int) { const unpacked before(*this); ++*this; return before; }
	unpacked operator--(int) { const unpacked before(*this); --*this; return before; }

	bool isnar()  const noexcept { return A::isnar(x); }
	bool iszero() const noexcept { return A::equal(x, unpacked(0).x); }
	bool isneg()  const noexcept { return A::less(x, unpacked(0).x); }
	bool ispos()  const noexcept { return !isneg(); }
	bool sign()   const noexcept { return isneg(); }
	int  scale()  const noexcept { return pack().scale(); }
	void setzero() noexcept { *this = unpacked(0); }
	void setnar() noexcept { *this = unpacked(SpecificValue::nar); }

	POSIT_NATIVE_INLINE friend unpacked operator+(const unpacked& a, const unpacked& b) { return unpacked(raw{}, A::add(a.x, b.x)); }
	POSIT_NATIVE_INLINE friend unpacked operator-(const unpacked& a, const unpacked& b) { return unpacked(raw{}, A::sub(a.x, b.x)); }
	POSIT_NATIVE_INLINE friend unpacked operator*(const unpacked& a, const unpacked& b) { return unpacked(raw{}, A::mul(a.x, b.x)); }
	POSIT_NATIVE_INLINE friend unpacked operator/(const unpacked& a, const unpacked& b) { return unpacked(raw{}, A::div(a.x, b.x)); }

	POSIT_NATIVE_INLINE friend bool operator==(const unpacked& a, const unpacked& b) noexcept { return A::equal(a.x, b.x); }
	POSIT_NATIVE_INLINE friend bool operator!=(const unpacked& a, const unpacked& b) noexcept { return !A::equal(a.x, b.x); }
	POSIT_NATIVE_INLINE friend bool operator< (const unpacked& a, const unpacked& b) noexcept { return A::less(a.x, b.x); }
	POSIT_NATIVE_INLINE friend bool operator> (const unpacked& a, const unpacked& b) noexcept { return A::less(b.x, a.x); }
	POSIT_NATIVE_INLINE friend bool operator<=(const unpacked& a, const unpacked& b) noexcept { return !A::less(b.x, a.x); }
	POSIT_NATIVE_INLINE friend bool operator>=(const unpacked& a, const unpacked& b) noexcept { return !A::less(a.x, b.x); }

	POSIT_NATIVE_INLINE friend unpacked abs(const unpacked& a) { return unpacked(raw{}, A::abs(a.x)); }
	POSIT_NATIVE_INLINE friend unpacked fabs(const unpacked& a) { return unpacked(raw{}, A::abs(a.x)); }
	POSIT_NATIVE_INLINE friend unpacked sqrt(const unpacked& a) { return unpacked(raw{}, A::sqrt(a.x)); }
	POSIT_NATIVE_INLINE friend unpacked fma(const unpacked& a, const unpacked& b, const unpacked& c) { return unpacked(raw{}, A::fma(a.x, b.x, c.x)); }
	POSIT_NATIVE_INLINE friend unpacked fmma(const unpacked& a, const unpacked& b, const unpacked& c, const unpacked& d, bool opIsAdd = true) { return unpacked(raw{}, A::fmma(a.x, b.x, c.x, opIsAdd ? d.x : A::neg(d.x))); }

	POSIT_NATIVE_INLINE friend unpacked min(const unpacked& a, const unpacked& b) { return unpacked(raw{}, A::min(a.x, b.x)); }
	POSIT_NATIVE_INLINE friend unpacked max(const unpacked& a, const unpacked& b) { return unpacked(raw{}, A::max(a.x, b.x)); }
	POSIT_NATIVE_INLINE friend unpacked copysign(const unpacked& a, const unpacked& b) { return unpacked(raw{}, A::copysign(a.x, b.x)); }

	// the functions that are calls take their arguments in registers
#define POSIT_UNPACKED_FUNCTION(name) \
	friend unpacked name(unpacked a) { return evaluate<posit_functions::function::name>([](posit_type p) { return name(p); }, a); }
#define POSIT_UNPACKED_FUNCTION_OF_TWO(name) \
	friend unpacked name(unpacked a, unpacked b) { return evaluate<posit_functions::function::name>([](posit_type p, posit_type q) { return name(p, q); }, a, b); }
#define POSIT_UNPACKED_INTEGER(name) \
	friend unpacked name(unpacked a) { return to_integer<posit_functions::direction::name>([](posit_type p) { return name(p); }, a); }
#define POSIT_UNPACKED_THROUGH_POSIT(name) \
	friend unpacked name(unpacked a) { return name(a.pack()); }
	POSIT_UNPACKED_FUNCTION(exp)
	POSIT_UNPACKED_FUNCTION(exp2)
	POSIT_UNPACKED_FUNCTION(exp10)
	POSIT_UNPACKED_FUNCTION(expm1)
	POSIT_UNPACKED_FUNCTION(log)
	POSIT_UNPACKED_FUNCTION(log2)
	POSIT_UNPACKED_FUNCTION(log10)
	POSIT_UNPACKED_FUNCTION(log1p)
	POSIT_UNPACKED_FUNCTION(sin)
	POSIT_UNPACKED_FUNCTION(cos)
	POSIT_UNPACKED_FUNCTION(tan)
	POSIT_UNPACKED_FUNCTION(cot)
	POSIT_UNPACKED_FUNCTION(sec)
	POSIT_UNPACKED_FUNCTION(csc)
	POSIT_UNPACKED_FUNCTION(asin)
	POSIT_UNPACKED_FUNCTION(acos)
	POSIT_UNPACKED_FUNCTION(atan)
	POSIT_UNPACKED_FUNCTION(sinh)
	POSIT_UNPACKED_FUNCTION(cosh)
	POSIT_UNPACKED_FUNCTION(tanh)
	POSIT_UNPACKED_FUNCTION(asinh)
	POSIT_UNPACKED_FUNCTION(acosh)
	POSIT_UNPACKED_FUNCTION(atanh)
	POSIT_UNPACKED_FUNCTION_OF_TWO(atan2)
	POSIT_UNPACKED_FUNCTION_OF_TWO(hypot)
	POSIT_UNPACKED_INTEGER(floor)
	POSIT_UNPACKED_INTEGER(ceil)
	POSIT_UNPACKED_INTEGER(trunc)
	POSIT_UNPACKED_INTEGER(round)
	POSIT_UNPACKED_THROUGH_POSIT(frac)
	POSIT_UNPACKED_THROUGH_POSIT(erf)
	POSIT_UNPACKED_THROUGH_POSIT(erfc)
	POSIT_UNPACKED_THROUGH_POSIT(tgamma)
	POSIT_UNPACKED_THROUGH_POSIT(lgamma)
#undef POSIT_UNPACKED_FUNCTION
#undef POSIT_UNPACKED_FUNCTION_OF_TWO
#undef POSIT_UNPACKED_INTEGER
#undef POSIT_UNPACKED_THROUGH_POSIT
	friend unpacked pow(unpacked a, unpacked b) {
		if constexpr (holds_value) return to_the_power(a, b.x);
		else return pow(a.pack(), b.pack());
	}
	friend unpacked pow(unpacked a, int y) { return to_the_power(a, y); }
	friend unpacked pow(unpacked a, double y) { return to_the_power(a, y); }      // y itself, not the posit next to it
	friend unpacked fmod(unpacked a, unpacked b) { return rest<false>([](posit_type p, posit_type q) { return fmod(p, q); }, a, b); }
	friend unpacked remainder(unpacked a, unpacked b) { return rest<true>([](posit_type p, posit_type q) { return remainder(p, q); }, a, b); }

	friend bool isnan(const unpacked& a) noexcept { return a.isnar(); }
	friend bool isnar(const unpacked& a) noexcept { return a.isnar(); }
	friend bool isinf(const unpacked&) noexcept { return false; }
	friend bool isfinite(const unpacked& a) noexcept { return !a.isnar(); }
	friend bool signbit(const unpacked& a) noexcept { return a.isneg(); }

	friend std::ostream& operator<<(std::ostream& out, const unpacked& a) { return out << a.pack(); }
	friend std::istream& operator>>(std::istream& in, unpacked& a) { posit_type p; in >> p; a = p; return in; }
};

template<typename T> struct is_unpacked_trait : std::false_type {};
template<typename Posit> struct is_unpacked_trait<unpacked<Posit>> : std::true_type {};
template<typename T> inline constexpr bool is_unpacked = is_unpacked_trait<T>::value;

}} // namespace sw::universal

namespace std {

	template<unsigned nbits, unsigned es, typename bt>
	class numeric_limits<sw::universal::unpacked<sw::universal::posit<nbits, es, bt>>> : public numeric_limits<sw::universal::posit<nbits, es, bt>> {
		using P = numeric_limits<sw::universal::posit<nbits, es, bt>>;
	public:
		using Real = sw::universal::unpacked<sw::universal::posit<nbits, es, bt>>;
		static constexpr Real min() { return P::min(); }
		static constexpr Real max() { return P::max(); }
		static constexpr Real lowest() { return P::lowest(); }
		static constexpr Real epsilon() { return P::epsilon(); }
		static constexpr Real round_error() { return P::round_error(); }
		static constexpr Real denorm_min() { return P::denorm_min(); }
		static constexpr Real infinity() { return P::infinity(); }
		static constexpr Real quiet_NaN() { return P::quiet_NaN(); }
		static constexpr Real signaling_NaN() { return P::signaling_NaN(); }
	};

}
