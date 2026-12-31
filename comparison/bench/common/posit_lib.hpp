#pragma once
// posit_lib.hpp: one interface over the posit libraries under test
//
// The same benchmark source is compiled against several libraries, selected by the include path
// and one macro:
//   POSIT_LIB_OLD       gonced8/universal (2020), the library PositNN requires
//   POSIT_LIB_UPSTREAM  stillwater-sc/universal main, untouched
//   POSIT_LIB_FORK      our optimized fork
//   POSIT_LIB_SOFTPOSIT SoftPosit, a C library with a few formats
// POSIT_LIB_OLD together with POSIT_FAST_SPECIALIZATION is the library of 2020 with its hand-written versions of
// posit<8,0>, <8,1>, <16,1> and <32,2>, which are off by default.
// Every library provides pt<nbits, es>, raw_bits() and lib_name().
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>

#if defined(POSIT_LIB_OLD)

#include <universal/posit/posit>
template<unsigned nbits, unsigned es> using pt = sw::unum::posit<nbits, es>;
template<std::size_t nbits, std::size_t es>
inline std::uint64_t raw_bits(const sw::unum::posit<nbits, es>& p) { return p.get().to_ullong(); }
#if defined(POSIT_FAST_SPECIALIZATION)
inline const char* lib_name() { return "old_fast"; }
#else
inline const char* lib_name() { return "old"; }
#endif
template<class T> struct is_posit_t : std::false_type {};
template<std::size_t n, std::size_t e> struct is_posit_t<sw::unum::posit<n, e>> : std::true_type {};

#elif defined(POSIT_LIB_UPSTREAM) || defined(POSIT_LIB_FORK)

#include <universal/number/posit/posit.hpp>
template<unsigned nbits, unsigned es> using pt = sw::universal::posit<nbits, es>;
template<unsigned nbits, unsigned es, typename bt>
inline std::uint64_t raw_bits(const sw::universal::posit<nbits, es, bt>& p) { return p.encoding(); }
template<class T> struct is_posit_t : std::false_type {};
template<unsigned n, unsigned e, typename bt> struct is_posit_t<sw::universal::posit<n, e, bt>> : std::true_type {};
#if defined(POSIT_LIB_FORK)
inline const char* lib_name() { return "fork"; }
#include <universal/number/posit/unpacked.hpp>
#define HAS_UNPACKED 1   // the fork's posits that stay doubles between operations
template<unsigned nbits, unsigned es> using upt = sw::universal::unpacked<sw::universal::posit<nbits, es>>;
template<class Posit> inline std::uint64_t raw_bits(const sw::universal::unpacked<Posit>& p) { return p.pack().encoding(); }
#else
inline const char* lib_name() { return "upstream"; }
#endif

#elif defined(POSIT_LIB_SOFTPOSIT)

#include "softposit.hpp"
template<unsigned nbits, unsigned es> using pt = soft_posit<nbits, es>;
template<unsigned nbits, unsigned es> inline std::uint64_t raw_bits(const soft_posit<nbits, es>& p) { return p.encoding(); }
inline const char* lib_name() { return SOFTPOSIT_NAME; }
template<class T> struct is_posit_t : std::false_type {};
template<unsigned n, unsigned e> struct is_posit_t<soft_posit<n, e>> : std::true_type {};

#else
#error "define POSIT_LIB_OLD, POSIT_LIB_UPSTREAM, POSIT_LIB_FORK or POSIT_LIB_SOFTPOSIT"
#endif

inline std::uint64_t raw_bits(float v)  { std::uint32_t u; __builtin_memcpy(&u, &v, 4); return u; }
inline std::uint64_t raw_bits(double v) { std::uint64_t u; __builtin_memcpy(&u, &v, 8); return u; }

template<class T> struct type_name_t;
template<> struct type_name_t<float>  { static std::string get() { return "float32"; } };
template<> struct type_name_t<double> { static std::string get() { return "float64"; } };
#if defined(__FLT16_MANT_DIG__)
inline std::uint64_t raw_bits(_Float16 v) { std::uint16_t u; __builtin_memcpy(&u, &v, 2); return u; }
template<> struct type_name_t<_Float16> { static std::string get() { return "float16"; } };
#endif
#if defined(POSIT_LIB_OLD)
template<std::size_t n, std::size_t e> struct type_name_t<sw::unum::posit<n, e>> {
	static std::string get() { return "posit" + std::to_string(n) + "es" + std::to_string(e); }
};
#elif defined(POSIT_LIB_SOFTPOSIT)
template<unsigned n, unsigned e> struct type_name_t<soft_posit<n, e>> {
	static std::string get() { return "posit" + std::to_string(n) + "es" + std::to_string(e); }
};
#else
template<unsigned n, unsigned e, typename bt> struct type_name_t<sw::universal::posit<n, e, bt>> {
	static std::string get() { return "posit" + std::to_string(n) + "es" + std::to_string(e); }
};
#endif
#if defined(HAS_UNPACKED)
template<class Posit> struct type_name_t<sw::universal::unpacked<Posit>> { static std::string get() { return "unpacked_" + type_name_t<Posit>::get(); } };
#endif
template<class T> std::string type_name_of() { return type_name_t<T>::get(); }

// the formats a library has: all of them, except in SoftPosit
#if defined(POSIT_LIB_SOFTPOSIT)
template<unsigned nbits, unsigned es> constexpr bool has_format = es == 2 || (nbits == 8 && es == 0) || (nbits == 16 && es == 1);
#else
template<unsigned nbits, unsigned es> constexpr bool has_format = true;
#endif

// the exact dot product: accumulate in the library's own quire, round once
#if defined(POSIT_LIB_OLD)
template<std::size_t nbits, std::size_t es>
inline sw::unum::posit<nbits, es> quire_dot(const sw::unum::posit<nbits, es>* a, const sw::unum::posit<nbits, es>* b, std::size_t n) {
	sw::unum::quire<nbits, es, nbits - 2> q;   // the capacity PositNN uses with QUIRE_MODE=1
	for (std::size_t i = 0; i < n; ++i) q += sw::unum::quire_mul(a[i], b[i]);
	sw::unum::posit<nbits, es> r;
	sw::unum::convert(q.to_value(), r);
	return r;
}
template<std::size_t nbits, std::size_t es>
inline sw::unum::posit<nbits, es> fused_madd(const sw::unum::posit<nbits, es>& a, const sw::unum::posit<nbits, es>& b, const sw::unum::posit<nbits, es>& c) {
	sw::unum::posit<nbits, es> r;
	sw::unum::convert(sw::unum::fma(a, b, c), r);
	return r;
}
#elif !defined(POSIT_LIB_SOFTPOSIT)
template<unsigned nbits, unsigned es, typename bt>
inline sw::universal::posit<nbits, es, bt> quire_dot(const sw::universal::posit<nbits, es, bt>* a, const sw::universal::posit<nbits, es, bt>* b, std::size_t n) {
	sw::universal::quire<sw::universal::posit<nbits, es, bt>> q;
	for (std::size_t i = 0; i < n; ++i) q += sw::universal::quire_mul(a[i], b[i]);
	return sw::universal::quire_resolve(q);
}
template<unsigned nbits, unsigned es, typename bt>
inline sw::universal::posit<nbits, es, bt> fused_madd(const sw::universal::posit<nbits, es, bt>& a, const sw::universal::posit<nbits, es, bt>& b, const sw::universal::posit<nbits, es, bt>& c) {
	return sw::universal::fma(a, b, c);
}
#endif
