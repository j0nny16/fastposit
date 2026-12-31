#pragma once
// softposit.hpp: SoftPosit (https://gitlab.com/cerlane/SoftPosit), a C library, behind the interface of the benchmarks
//
// It has posit<8,0>, posit<16,1> and posit<32,2> as types of their own, and every width up to 32 bits with es = 2 as
// posit_2_t. There is no posit<8,1>.
#include <cstddef>
#include <cstdint>
extern "C" {
#include "softposit.h"
}

template<unsigned nbits, unsigned es> struct soft_ops;   // the C functions of one format

#define SOFT_FORMAT(nbits, es, integer) \
template<> struct soft_ops<nbits, es> { \
	using type = posit##nbits##_t; \
	static type add(type a, type b) { return p##nbits##_add(a, b); } \
	static type sub(type a, type b) { return p##nbits##_sub(a, b); } \
	static type mul(type a, type b) { return p##nbits##_mul(a, b); } \
	static type div(type a, type b) { return p##nbits##_div(a, b); } \
	static type fma(type a, type b, type c) { return p##nbits##_mulAdd(a, b, c); } \
	static type sqrt(type a) { return p##nbits##_sqrt(a); } \
	static bool lt(type a, type b) { return p##nbits##_lt(a, b); } \
	static type from(double d) { return convertDoubleToP##nbits(d); } \
	static double to(type a) { return convertP##nbits##ToDouble(a); } \
	static type set(std::uint64_t u) { type a; a.v = integer(u); return a; } \
	static std::uint64_t bits(type a) { return integer(a.v); } \
	static type dot(const type* a, const type* b, std::size_t n) { \
		auto q = q##nbits##Clr(); \
		for (std::size_t i = 0; i < n; ++i) q = q##nbits##_fdp_add(q, a[i], b[i]); \
		return q##nbits##_to_p##nbits(q); \
	} \
};
SOFT_FORMAT(8, 0, std::uint8_t)
SOFT_FORMAT(16, 1, std::uint16_t)
SOFT_FORMAT(32, 2, std::uint32_t)
#undef SOFT_FORMAT

template<unsigned nbits> struct soft_ops<nbits, 2> {   // held in the upper bits of 32
	using type = posit_2_t;
	static type add(type a, type b) { return pX2_add(a, b, int(nbits)); }
	static type sub(type a, type b) { return pX2_sub(a, b, int(nbits)); }
	static type mul(type a, type b) { return pX2_mul(a, b, int(nbits)); }
	static type div(type a, type b) { return pX2_div(a, b, int(nbits)); }
	static type fma(type a, type b, type c) { return pX2_mulAdd(a, b, c, int(nbits)); }
	static type sqrt(type a) { return pX2_sqrt(a, int(nbits)); }
	static bool lt(type a, type b) { return pX2_lt(a, b); }
	static type from(double d) { return convertDoubleToPX2(d, int(nbits)); }
	static double to(type a) { return convertPX2ToDouble(a); }
	static type set(std::uint64_t u) { type a; a.v = std::uint32_t(u << (32 - nbits)); return a; }
	static std::uint64_t bits(type a) { return std::uint32_t(a.v) >> (32 - nbits); }
	static type dot(const type* a, const type* b, std::size_t n) {
		auto q = qX2Clr();
		for (std::size_t i = 0; i < n; ++i) q = qX2_fdp_add(q, a[i], b[i]);
		return qX2_to_pX2(q, int(nbits));
	}
};

template<unsigned nbits, unsigned es> struct soft_posit {
	using ops = soft_ops<nbits, es>;
	typename ops::type p;
	soft_posit() = default;
	explicit soft_posit(typename ops::type x) : p(x) {}
	explicit soft_posit(double d) : p(ops::from(d)) {}
	explicit operator double() const { return ops::to(p); }
	explicit operator float() const { return float(ops::to(p)); }
	std::uint64_t encoding() const { return ops::bits(p); }
	void setbits(std::uint64_t u) { p = ops::set(u); }
	bool iszero() const { return encoding() == 0; }
	bool isnar() const { return encoding() == (1ull << (nbits - 1)); }
	bool isneg() const { return (encoding() >> (nbits - 1)) & 1u; }
	soft_posit operator-() const { soft_posit r; r.setbits((~encoding() + 1u) & ((1ull << nbits) - 1u)); return r; }
	friend soft_posit operator+(const soft_posit& a, const soft_posit& b) { return soft_posit(ops::add(a.p, b.p)); }
	friend soft_posit operator-(const soft_posit& a, const soft_posit& b) { return soft_posit(ops::sub(a.p, b.p)); }
	friend soft_posit operator*(const soft_posit& a, const soft_posit& b) { return soft_posit(ops::mul(a.p, b.p)); }
	friend soft_posit operator/(const soft_posit& a, const soft_posit& b) { return soft_posit(ops::div(a.p, b.p)); }
	friend bool operator<(const soft_posit& a, const soft_posit& b) { return ops::lt(a.p, b.p); }
	friend soft_posit sqrt(const soft_posit& a) { return soft_posit(ops::sqrt(a.p)); }
	friend soft_posit fused_madd(const soft_posit& a, const soft_posit& b, const soft_posit& c) { return soft_posit(ops::fma(a.p, b.p, c.p)); }
	friend soft_posit quire_dot(const soft_posit* a, const soft_posit* b, std::size_t n) {
		return soft_posit(ops::dot(reinterpret_cast<const typename ops::type*>(a), reinterpret_cast<const typename ops::type*>(b), n));
	}
};
template<> struct soft_posit<8, 1>;   // does not exist in SoftPosit
