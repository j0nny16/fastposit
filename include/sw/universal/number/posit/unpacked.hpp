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
			constexpr int limit = int(posit_word::max_scale<nbits, es>);
			for (int i = 0; i < 4096; ++i) {
				const int  exponent = i & 2047, e = exponent - 1023, k = e >> es;
				const bool even     = e >= -limit && e < limit && int(nbits) - 3 - int(es) - (k ^ (k >> 31)) >= 0;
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

	// an operation in integers, for the rare results that a double leaves open
	template<posit_native::operation op, unsigned nbits, unsigned es>
	POSIT_UNPACKED_COLD double in_words(double x, double y) noexcept {
		if (x != x || y != y) return std::bit_cast<double>(posit_native::quiet_nan);
		const posit_word::word a = posit_native::encode<nbits, es>(x), b = posit_native::encode<nbits, es>(y);
		posit_word::word c;
		if constexpr (op == posit_native::operation::mul) c = posit_word::mul<nbits, es>(a, b);
		else if constexpr (op == posit_native::operation::div) c = (b == 0u) ? posit_word::nar<nbits> : (a == 0u) ? 0u : posit_word::div<nbits, es>(a, b);
		else c = posit_word::add<nbits, es>(a, b);
		return posit_native::value<nbits, es>(code(c));
	}
	template<unsigned nbits, unsigned es>
	POSIT_UNPACKED_COLD double fma_in_words(double x, double y, double z) noexcept {
		if (x != x || y != y || z != z) return std::bit_cast<double>(posit_native::quiet_nan);
		return posit_native::value<nbits, es>(code(posit_word::fma<nbits, es>(posit_native::encode<nbits, es>(x), posit_native::encode<nbits, es>(y), posit_native::encode<nbits, es>(z))));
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
			const double s = x + y, m = addend_of(s), r = (s + m) - m;
			if constexpr (narrow) {
				if (r != r) [[unlikely]] return nearest_power<nbits, es>(s);
			}
			else if (!(std::fabs((s - r) + posit_native::sum_error(x, y, s)) <= posit_native::half_step(m))) [[unlikely]] return in_words<posit_native::operation::add, nbits, es>(x, y);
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
			else {
#if defined(__FMA__) || defined(__ARM_FEATURE_FMA)
				const double r = std::fma(x, y, m) - m;
				if (r != r) [[unlikely]] return in_words<posit_native::operation::mul, nbits, es>(x, y);
#else
				const double r = (s + m) - m;
				if (!(std::fabs(s - r) < posit_native::half_step(m))) [[unlikely]] return in_words<posit_native::operation::mul, nbits, es>(x, y);
#endif
				return r;
			}
		}

		POSIT_NATIVE_INLINE static storage div(storage x, storage y) noexcept {
			const double s = x / y, m = addend_of(s), r = (s + m) - m;
			if constexpr (narrow) {
				if (r != r) [[unlikely]] return nearest_power<nbits, es>(s);
			}
			else if (!(std::fabs(s - r) < posit_native::half_step(m))) [[unlikely]] return in_words<posit_native::operation::div, nbits, es>(x, y);
			return r;
		}

		POSIT_NATIVE_INLINE static storage sqrt(storage x) noexcept {
			const double s = posit_native::root(x), m = addend_of(s), r = (s + m) - m;
			if constexpr (narrow) {
				if (r != r) [[unlikely]] return nearest_power<nbits, es>(s);
			}
			else if (!(std::fabs(s - r) < posit_native::half_step(m))) [[unlikely]] return from(universal::sqrt(to(x)));
			return r;
		}

		POSIT_NATIVE_INLINE static storage fma(storage x, storage y, storage z) noexcept {
			if constexpr (!posit_native::fused<nbits, es>) return from(universal::fma(to(x), to(y), to(z)));
			else {
				const double p = x * y, lost = narrow ? 0.0 : std::fma(x, y, -p), s = p + z;
				const double error = posit_native::sum_error(p, z, s), m = addend_of(s), r = (s + m) - m;
				const double room  = posit_native::half_step(m) - std::fabs(s - r);
				if (!(narrow ? std::fabs(error) <= room : (std::fabs(error) + std::fabs(lost)) * 1024.0 <= room)) [[unlikely]] return fma_in_words<nbits, es>(x, y, z);
				return r;
			}
		}

		POSIT_NATIVE_INLINE static storage neg(storage x) noexcept { return -x; }
		POSIT_NATIVE_INLINE static storage abs(storage x) noexcept { return std::fabs(x); }
		POSIT_NATIVE_INLINE static bool isnar(storage x) noexcept { return x != x; }
		POSIT_NATIVE_INLINE static bool equal(storage x, storage y) noexcept { return (x == y) | ((x != x) & (y != y)); }
		POSIT_NATIVE_INLINE static bool less(storage x, storage y) noexcept { return (y == y) & !(x >= y); }      // NaR is less than every number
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
		POSIT_NATIVE_INLINE static storage neg(storage x) noexcept { return (0u - x) & posit_native::mask<nbits>; }
		POSIT_NATIVE_INLINE static std::int32_t extended(storage x) noexcept { return std::int32_t(x << (32u - nbits)); }
		POSIT_NATIVE_INLINE static storage abs(storage x) noexcept { return (extended(x) < 0) ? neg(x) : x; }
		POSIT_NATIVE_INLINE static bool isnar(storage x) noexcept { return x == posit_native::nar<nbits>; }
		POSIT_NATIVE_INLINE static bool equal(storage x, storage y) noexcept { return x == y; }
		POSIT_NATIVE_INLINE static bool less(storage x, storage y) noexcept { return extended(x) < extended(y); }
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
		static storage neg(const storage& x) { return -x; }
		static storage abs(const storage& x) { return x.abs(); }
		static bool isnar(const storage& x) noexcept { return x.isnar(); }
		static bool equal(const storage& x, const storage& y) noexcept { return x == y; }
		static bool less(const storage& x, const storage& y) noexcept { return x < y; }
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
	friend unpacked fmma(const unpacked& a, const unpacked& b, const unpacked& c, const unpacked& d, bool opIsAdd = true) { return universal::fmma(a.pack(), b.pack(), c.pack(), d.pack(), opIsAdd); }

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

///////////////////////////////////////////////////////////////////////////////
// the mathematical functions, those of the posit

#define POSIT_UNPACKED_UNARY(function) \
	template<unsigned nbits, unsigned es, typename bt> \
	inline unpacked<posit<nbits, es, bt>> function(const unpacked<posit<nbits, es, bt>>& a) { return function(a.pack()); }
#define POSIT_UNPACKED_BINARY(function) \
	template<unsigned nbits, unsigned es, typename bt> \
	inline unpacked<posit<nbits, es, bt>> function(const unpacked<posit<nbits, es, bt>>& a, const unpacked<posit<nbits, es, bt>>& b) { return function(a.pack(), b.pack()); }
POSIT_UNPACKED_UNARY(exp)
POSIT_UNPACKED_UNARY(exp2)
POSIT_UNPACKED_UNARY(exp10)
POSIT_UNPACKED_UNARY(expm1)
POSIT_UNPACKED_UNARY(log)
POSIT_UNPACKED_UNARY(log2)
POSIT_UNPACKED_UNARY(log10)
POSIT_UNPACKED_UNARY(log1p)
POSIT_UNPACKED_UNARY(sin)
POSIT_UNPACKED_UNARY(cos)
POSIT_UNPACKED_UNARY(tan)
POSIT_UNPACKED_UNARY(asin)
POSIT_UNPACKED_UNARY(acos)
POSIT_UNPACKED_UNARY(atan)
POSIT_UNPACKED_UNARY(sinh)
POSIT_UNPACKED_UNARY(cosh)
POSIT_UNPACKED_UNARY(tanh)
POSIT_UNPACKED_UNARY(asinh)
POSIT_UNPACKED_UNARY(acosh)
POSIT_UNPACKED_UNARY(atanh)
POSIT_UNPACKED_UNARY(floor)
POSIT_UNPACKED_UNARY(ceil)
POSIT_UNPACKED_UNARY(trunc)
POSIT_UNPACKED_UNARY(round)
POSIT_UNPACKED_BINARY(pow)
POSIT_UNPACKED_BINARY(atan2)
POSIT_UNPACKED_BINARY(hypot)
POSIT_UNPACKED_BINARY(fmod)
POSIT_UNPACKED_BINARY(min)
POSIT_UNPACKED_BINARY(max)
POSIT_UNPACKED_BINARY(copysign)
#undef POSIT_UNPACKED_UNARY
#undef POSIT_UNPACKED_BINARY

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
