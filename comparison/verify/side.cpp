// side.cpp: see side.hpp. Compile with -DSIDE=reference -Dsw=sw_ref against upstream and with
// -DSIDE=candidate against the fork; GROUP names the group and CONFIGS lists its nbits, es pairs.
#include <cstring>
#include <vector>
#include <universal/number/posit/posit.hpp>
#include "side.hpp"

namespace {

template<class T> u64 bits_of(T v) {
	if constexpr (sizeof(T) == 4) { u32 u; std::memcpy(&u, &v, 4); return u; }
	else { u64 u; std::memcpy(&u, &v, 8); return u; }
}
double as_double(u64 u) { double v; std::memcpy(&v, &u, 8); return v; }
float as_float(u64 u) { u32 w = u32(u); float v; std::memcpy(&v, &w, 4); return v; }
// x87: 64 bits of significand with the leading 1 explicit, and 16 bits of sign and exponent
long double as_long_double(u64 significand, u64 top) {
	unsigned char raw[sizeof(long double)] = {};
	const std::uint16_t sign_exponent = std::uint16_t(top);
	std::memcpy(raw, &significand, 8); std::memcpy(raw + 8, &sign_exponent, 2);
	long double v; std::memcpy(&v, raw, sizeof v); return v;
}

template<unsigned nbits, unsigned es>
struct Ops {
	using P = sw::universal::posit<nbits, es>;
	static P p(u64 u) { P x; x.setbits(u); return x; }
	static u64 r(const P& x) { return x.encoding(); }

#define OP(name, expr) static void name(const u64* a, const u64* b, const u64* c, const u64* d, u64* out, std::size_t n) { \
		(void)b; (void)c; (void)d; for (std::size_t i = 0; i < n; ++i) out[i] = (expr); }
	OP(add, r(p(a[i]) + p(b[i])))
	OP(sub, r(p(a[i]) - p(b[i])))
	OP(mul, r(p(a[i]) * p(b[i])))
	OP(div, r(p(a[i]) / p(b[i])))
	OP(less, u64(p(a[i]) < p(b[i])) | u64(p(a[i]) <= p(b[i])) << 1 | u64(p(a[i]) == p(b[i])) << 2 | u64(p(a[i]) != p(b[i])) << 3
	      | u64(p(a[i]) > p(b[i])) << 4 | u64(p(a[i]) >= p(b[i])) << 5)
	OP(fma_, r(sw::universal::fma(p(a[i]), p(b[i]), p(c[i]))))
	OP(fam_, r(sw::universal::fam(p(a[i]), p(b[i]), p(c[i]))))
	OP(fmma_, r(sw::universal::fmma(p(a[i]), p(b[i]), p(c[i]), p(d[i]), (a[i] ^ d[i]) & 1u)))
	OP(neg, r(-p(a[i])))
	OP(abs_, r(sw::universal::abs(p(a[i]))))
	OP(sqrt_, r(sw::universal::sqrt(p(a[i]))))
	OP(reciprocal, r(p(a[i]).reciprocal()))
	OP(to_double, bits_of(double(p(a[i]))))
	OP(to_float, bits_of(float(p(a[i]))))
	OP(to_long_double, bits_of(double((long double)(p(a[i])))))
	OP(to_int, u64(int(p(a[i]))))
	OP(to_int64, u64((long long)(p(a[i]))))
	OP(to_uint, u64((unsigned)(p(a[i]))))
	OP(to_uint64, u64((unsigned long long)(p(a[i]))))
	OP(from_double, r(P(as_double(a[i]))))
	OP(from_float, r(P(as_float(a[i]))))
	OP(from_int, r(P(int(u32(a[i])))))
	OP(from_int64, r(P((long long)(a[i]))))
	OP(from_uint64, r(P((unsigned long long)(a[i]))))
	OP(from_uint, r(P(unsigned(u32(a[i])))))
	OP(from_short, r(P(short(a[i]))) | r(P((unsigned short)(a[i]))) << 32)
	OP(from_char, r(P((signed char)(a[i]))) | r(P((unsigned char)(a[i]))) << 32)
	OP(from_long_double, r(P(as_long_double(a[i], b[i]))))
	OP(flags, u64(p(a[i]).isnar()) | u64(p(a[i]).iszero()) << 1 | u64(p(a[i]).isneg()) << 2 | u64(p(a[i]).isone()) << 3
	      | u64(p(a[i]).ispos()) << 4 | u64(p(a[i]).isminusone()) << 5 | u64(p(a[i]).ispowerof2()) << 6 | u64(p(a[i]).isinteger()) << 7)
	OP(scale, u64(p(a[i]).iszero() || p(a[i]).isnar() ? 0 : p(a[i]).scale()))
	OP(next, r([](P x) { ++x; return x; }(p(a[i]))))
	OP(previous, r([](P x) { --x; return x; }(p(a[i]))))
	OP(to_p8e0,  (sw::universal::posit<8, 0>(p(a[i])).encoding()))
	OP(to_p8e2,  (sw::universal::posit<8, 2>(p(a[i])).encoding()))
	OP(to_p16e1, (sw::universal::posit<16, 1>(p(a[i])).encoding()))
	OP(to_p16e2, (sw::universal::posit<16, 2>(p(a[i])).encoding()))
	OP(to_p32e2, (sw::universal::posit<32, 2>(p(a[i])).encoding()))
	OP(m_exp, r(sw::universal::exp(p(a[i]))))
	OP(m_exp2, r(sw::universal::exp2(p(a[i]))))
	OP(m_exp10, r(sw::universal::exp10(p(a[i]))))
	OP(m_expm1, r(sw::universal::expm1(p(a[i]))))
	OP(m_log, r(sw::universal::log(p(a[i]))))
	OP(m_log2, r(sw::universal::log2(p(a[i]))))
	OP(m_log10, r(sw::universal::log10(p(a[i]))))
	OP(m_log1p, r(sw::universal::log1p(p(a[i]))))
	OP(m_sin, r(sw::universal::sin(p(a[i]))))
	OP(m_cos, r(sw::universal::cos(p(a[i]))))
	OP(m_tan, r(sw::universal::tan(p(a[i]))))
	OP(m_asin, r(sw::universal::asin(p(a[i]))))
	OP(m_acos, r(sw::universal::acos(p(a[i]))))
	OP(m_atan, r(sw::universal::atan(p(a[i]))))
	OP(m_cot, r(sw::universal::cot(p(a[i]))))
	OP(m_sec, r(sw::universal::sec(p(a[i]))))
	OP(m_csc, r(sw::universal::csc(p(a[i]))))
	OP(m_sinh, r(sw::universal::sinh(p(a[i]))))
	OP(m_cosh, r(sw::universal::cosh(p(a[i]))))
	OP(m_tanh, r(sw::universal::tanh(p(a[i]))))
	OP(m_asinh, r(sw::universal::asinh(p(a[i]))))
	OP(m_acosh, r(sw::universal::acosh(p(a[i]))))
	OP(m_atanh, r(sw::universal::atanh(p(a[i]))))
	OP(m_erf, r(sw::universal::erf(p(a[i]))))
	OP(m_erfc, r(sw::universal::erfc(p(a[i]))))
	OP(m_tgamma, r(sw::universal::tgamma(p(a[i]))))
	OP(m_lgamma, r(sw::universal::lgamma(p(a[i]))))
	OP(m_floor, r(sw::universal::floor(p(a[i]))))
	OP(m_ceil, r(sw::universal::ceil(p(a[i]))))
	OP(m_trunc, r(sw::universal::trunc(p(a[i]))))
	OP(m_round, r(sw::universal::round(p(a[i]))))
	OP(m_atan2, r(sw::universal::atan2(p(a[i]), p(b[i]))))
	OP(m_hypot, r(sw::universal::hypot(p(a[i]), p(b[i]))))
	OP(m_pow, r(sw::universal::pow(p(a[i]), p(b[i]))))
	OP(m_fmod, r(sw::universal::fmod(p(a[i]), p(b[i]))))
	OP(m_remainder, r(sw::universal::remainder(p(a[i]), p(b[i]))))
	OP(m_min, r(sw::universal::min(p(a[i]), p(b[i]))))
	OP(m_max, r(sw::universal::max(p(a[i]), p(b[i]))))
	OP(m_copysign, r(sw::universal::copysign(p(a[i]), p(b[i]))))
	OP(m_nextafter, r(sw::universal::nextafter(p(a[i]), p(b[i]))))
	OP(m_pow_int, r(sw::universal::pow(p(a[i]), int(b[i] % 41u) - 20)))
	OP(m_pow_double, r(sw::universal::pow(p(a[i]), as_double(b[i]))))
#undef OP
	// the exact dot product through the quire, one product at a time
	static u64 dot(const u64* a, const u64* b, std::size_t n) {
		sw::universal::quire<P> q;
		for (std::size_t i = 0; i < n; ++i) q += sw::universal::quire_mul(p(a[i]), p(b[i]));
		return r(sw::universal::quire_resolve(q));
	}
	// sums, differences and products mixed in one quire
	static u64 mixed(const u64* a, const u64* b, std::size_t n) {
		sw::universal::quire<P> q;
		for (std::size_t i = 0; i < n; ++i) {
			switch (i % 4u) {
			case 0: q += sw::universal::quire_mul(p(a[i]), p(b[i])); break;
			case 1: q += p(a[i]); break;
			case 2: q -= sw::universal::quire_mul(p(a[i]), p(b[i])); break;
			default: q -= p(b[i]); break;
			}
		}
		return r(sw::universal::quire_resolve(q));
	}
	static u64 fdp(const u64* a, const u64* b, std::size_t n) {
		std::vector<P> x(n), y(n);
		for (std::size_t i = 0; i < n; ++i) { x[i] = p(a[i]); y[i] = p(b[i]); }
		return r(sw::universal::fdp(x, y));
	}

	// the state of the quire after every step: sign, flags and all limbs, not only the resolved value.
	// A capacity of 2 bits lets sums overflow, and the quire of a wider limb takes its own path
	template<unsigned capacity, typename Limb>
	static void trace_one(const u64* a, const u64* b, std::size_t n, u64& hash) {
		using Q = sw::universal::quire<P, capacity, Limb>;
		auto mix = [&hash](u64 v) { hash = (hash ^ v) * 0x9e3779b97f4a7c15ull; hash ^= hash >> 29; };
		Q q, other;
		for (std::size_t i = 0; i < n; ++i) {
			const P x = p(a[i]), y = p(b[i]);
			switch ((a[i] ^ (b[i] >> 1) ^ i) % 8u) {
			case 0: case 1: case 2: q += sw::universal::quire_mul(x, y); break;
			case 3: q -= sw::universal::quire_mul(x, y); break;
			case 4: q += x; other -= y; break;
			case 5: other += sw::universal::quire_mul(y, x); q += other; break;
			case 6: q -= other; break;
			default: {   // floats also reach past either end of a small quire
				const float far = (i % 3u == 0u) ? 1.0f : (i % 3u == 1u) ? 0x1p100f : 0x1p-100f, f = float(y) * far;
				if (y.isnar() || !(f - f == 0.0f)) break;
				sw::universal::blocktriple<23, sw::universal::BlockTripleOperator::REP, u32> v{f};
				q -= v;
				break;
			}
			}
			mix(u64(q.sign()) | u64(q.isnar()) << 1 | u64(q.iszero()) << 2 | u64(q.isoverflow()) << 3 | u64(q.isnan()) << 4);
			mix(u64(q.scale()));
			for (unsigned k = 0; k < Q::accumulator_type::nrBlocks; ++k) mix(u64(q.accumulator().block(k)));
			mix(bits_of(q.template convert_to<double>()));
			mix(r(sw::universal::quire_resolve(q)));
			mix(u64(q < other) | u64(q == other) << 1);
			if (q.isoverflow() || q.isnar()) q.reset();
		}
	}
	static u64 trace(const u64* a, const u64* b, std::size_t n) {
		u64 hash = 1;
		trace_one<31, u32>(a, b, n, hash);
		trace_one<2, u32>(a, b, n, hash);
		trace_one<40, u64>(a, b, n, hash);
		return hash;
	}
	static u64 fdp_strides(const u64* a, const u64* b, std::size_t n) {
		std::vector<P> x(n), y(n);
		for (std::size_t i = 0; i < n; ++i) { x[i] = p(a[i]); y[i] = p(b[i]); }
		u64 hash = 1;
		for (std::size_t sx = 0; sx < 4; ++sx) for (std::size_t sy = 0; sy < 4; ++sy) {
			hash = hash * 0x9e3779b97f4a7c15ull ^ r(sw::universal::fdp_stride(n + (sx == 3), x, sx, y, sy));
			sw::universal::quire<P> q;
			q = x[0];
			sw::universal::fdp_qc(q, n, x, sx, y, sy);
			hash = hash * 0x9e3779b97f4a7c15ull ^ r(sw::universal::quire_resolve(q));
		}
		return hash;
	}

	static void enter(Library& lib) {
		Side s;
		s.ops = { {"add", add}, {"sub", sub}, {"mul", mul}, {"div", div}, {"less", less}, {"fma", fma_}, {"fam", fam_}, {"fmma", fmma_},
			{"neg", neg}, {"abs", abs_}, {"sqrt", sqrt_}, {"reciprocal", reciprocal},
			{"to_double", to_double}, {"to_float", to_float}, {"to_long_double", to_long_double}, {"to_int", to_int}, {"to_int64", to_int64}, {"to_uint", to_uint}, {"to_uint64", to_uint64},
			{"from_double", from_double}, {"from_float", from_float}, {"from_int", from_int}, {"from_int64", from_int64},
			{"from_uint64", from_uint64}, {"from_uint", from_uint}, {"from_short", from_short}, {"from_char", from_char}, {"from_long_double", from_long_double},
			{"flags", flags}, {"scale", scale}, {"next", next}, {"previous", previous},
			{"to_p8e0", to_p8e0}, {"to_p8e2", to_p8e2}, {"to_p16e1", to_p16e1}, {"to_p16e2", to_p16e2}, {"to_p32e2", to_p32e2} };
#if defined(MATH_FUNCTIONS)   // each call costs upstream microseconds: checked in a program of its own
		s.ops = { {"exp", m_exp}, {"exp2", m_exp2}, {"exp10", m_exp10}, {"expm1", m_expm1}, {"log", m_log}, {"log2", m_log2}, {"log10", m_log10}, {"log1p", m_log1p}, {"sin", m_sin}, {"cos", m_cos}, {"tan", m_tan}, {"asin", m_asin}, {"acos", m_acos}, {"atan", m_atan}, {"cot", m_cot}, {"sec", m_sec}, {"csc", m_csc}, {"sinh", m_sinh}, {"cosh", m_cosh}, {"tanh", m_tanh}, {"asinh", m_asinh}, {"acosh", m_acosh}, {"atanh", m_atanh}, {"erf", m_erf}, {"erfc", m_erfc}, {"tgamma", m_tgamma}, {"lgamma", m_lgamma}, {"floor", m_floor}, {"ceil", m_ceil}, {"trunc", m_trunc}, {"round", m_round}, {"atan2", m_atan2}, {"hypot", m_hypot}, {"pow", m_pow}, {"fmod", m_fmod}, {"remainder", m_remainder}, {"min", m_min}, {"max", m_max}, {"copysign", m_copysign}, {"nextafter", m_nextafter}, {"pow_int", m_pow_int}, {"pow_double", m_pow_double} };
#endif
		s.dots = { {"dot", dot}, {"mixed", mixed}, {"fdp", fdp}, {"trace", trace}, {"fdp_strides", fdp_strides} };
		lib[std::to_string(nbits) + "," + std::to_string(es)] = s;
	}
};

template<unsigned... cfg> struct Group;
template<> struct Group<> { static void enter(Library&) {} };
template<unsigned nbits, unsigned es, unsigned... rest> struct Group<nbits, es, rest...> {
	static void enter(Library& lib) { Ops<nbits, es>::enter(lib); Group<rest...>::enter(lib); }
};

} // namespace

#define PASTE2(a, b, c) a##b##c
#define PASTE(a, b, c) PASTE2(a, b, c)
void PASTE(SIDE, _group_, GROUP)(Library& lib) { Group<CONFIGS>::enter(lib); }
