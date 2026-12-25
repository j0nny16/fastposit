#pragma once
// operands.hpp: operands for one operation on posits of up to 32 bits, of four kinds: anywhere, around 1, next to the
// ties of the result, and the corner cases. Built with posit_word only, so that arithmetic under test cannot steer its
// own test
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <utility>
#include <universal/number/posit/posit_word.hpp>
#include "near_tie.hpp"

namespace pw = sw::universal::posit_word;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i64 = std::int64_t;

// ---------------------------------------------------------------------------------------------
// the reference, and values of encodings, independent of posit_native

// as posit<>::convert_ieee754 does it
template<unsigned nbits, unsigned es>
static u32 ref_from_double(double x) {
	const u64 bits = std::bit_cast<u64>(x);
	const bool s = (bits >> 63) != 0;
	const u64 rawExp = (bits >> 52) & 0x7FF;
	const u64 rawFrac = bits & ((u64(1) << 52) - 1);
	if (rawExp == 0x7FF) return u32(pw::nar<nbits>);
	if (rawExp == 0 && rawFrac == 0) return 0;
	int scale;
	u64 fraction;
	if (rawExp == 0) {
		const int msb = 64 - std::countl_zero(rawFrac);
		scale = msb - 1023 - 52;
		fraction = (rawFrac << (53 - msb)) & ((u64(1) << 52) - 1);
	}
	else { scale = int(rawExp) - 1023; fraction = rawFrac; }
	return u32(pw::from_fields<nbits, es>(s, scale, fraction << 12));
}

// the value of an n-bit posit, n <= 40, that is not NaR: exact, as every value here has at most 40 bits
static double value_of(u64 u, unsigned n, unsigned es) {
	const u64 mask = (u64(1) << n) - 1;
	u &= mask;
	if (u == 0) return 0.0;
	const bool negative = ((u >> (n - 1)) & 1) != 0;
	if (negative) u = (0 - u) & mask;
	const u64 y = u << (64 - n + 1);                 // the regime on top
	const bool ones = (y >> 63) != 0;
	const int run = std::countl_zero(ones ? ~y : y);  // zeros below the encoding end a run of ones
	const int k = ones ? run - 1 : -run;
	u64 rest = (run + 1 < 64) ? y << (run + 1) : 0;
	int e = 0;
	if (es > 0) { e = int(rest >> (64 - es)); rest <<= es; }
	const double m = 1.0 + std::ldexp(double(rest >> 12), -52);
	const double v = std::ldexp(m, (k << es) + e);
	return negative ? -v : v;
}

// ---------------------------------------------------------------------------------------------

enum Kind { uniform, one, tie, edge, KINDS };
[[maybe_unused]] static const char* kind_name[KINDS] = { "uniform", "one", "tie", "edge" };
enum Op { ADD, SUB, MUL, DIV, SQRT, FMA, FMMA, FROM_DOUBLE, CONVERT, OPS };
[[maybe_unused]] static const char* op_name[OPS] = { "add", "sub", "mul", "div", "sqrt", "fma", "fmma", "from_double", "convert" };

struct Rng {
	std::mt19937_64 g;
	explicit Rng(u64 seed) : g(seed) {}
	u64 operator()() { return g(); }
	u64 below(u64 n) { return g() % n; }
	int between(int lo, int hi) { return lo + int(g() % u64(hi - lo + 1)); }
	bool coin() { return (g() & 1) != 0; }
};

// the type near_tie_product asks for, on posit_word
template<unsigned N, unsigned E>
struct Stand {
	static constexpr unsigned nbits = N, es = E;
	u32 c = 0;
	Stand() = default;
	Stand(int v) : c(ref_from_double<N, E>(double(v))) {}
	Stand(double v) : c(ref_from_double<N, E>(v)) {}
	Stand& operator++() { c = u32((c + 1u) & pw::mask<N>); return *this; }
	explicit operator double() const { return value_of(c, N, E); }
};

template<unsigned nbits, unsigned es>
struct Gen {
	static constexpr u32 M = u32(pw::mask<nbits>);
	static constexpr u32 NaR = u32(pw::nar<nbits>);
	static constexpr u32 maxpos = u32(pw::maxpos<nbits>);
	static constexpr int S = int(pw::max_scale<nbits, es>);

	static u32 neg(u32 c) { return u32(0u - c) & M; }
	static u32 step(u32 c, int k) { return u32(c + u32(k)) & M; }
	static u32 from(double x) { return ref_from_double<nbits, es>(x); }
	static double val(u32 c) { return (c == NaR) ? std::numeric_limits<double>::quiet_NaN() : value_of(c, nbits, es); }
	static u32 sign(Rng& r, u32 c) { return r.coin() ? neg(c) : c; }

	// a positive encoding: anywhere, near 1, or near the ends
	static u32 positive(Rng& r) {
		const u64 x = r();
		switch (x % 6) {
		case 0: case 1: case 2: return u32(1 + (x >> 8) % maxpos);
		case 3: { const u32 one_ = u32(1) << (nbits - 2); const u32 w = u32(1) << (nbits > 6 ? nbits - 4 : 1); return u32(one_ - w + (x >> 8) % (2 * w)); }
		case 4: return u32(((x >> 8) & 1) ? 1 + (x >> 16) % 40 % maxpos : maxpos - (x >> 16) % 40 % maxpos);
		default: {   // around the regime steps
			const u32 m = u32((maxpos << ((x >> 8) % (nbits - 1))) & maxpos);
			const u32 v = u32((((x >> 20) & 1) ? m : (maxpos ^ m)) + u32((x >> 24) % 7) - 3u);
			return (v >= 1 && v <= maxpos) ? v : 1u;
		}
		}
	}
	// the value halfway, on the bit string, between a positive encoding and the next one
	static double tie_of(u32 c) { return value_of((u64(c) << 1) | 1u, nbits + 1u, es); }
	static double tie_value(Rng& r) {
		u32 c = positive(r);
		if (c >= maxpos) c = maxpos - 1;
		const double v = tie_of(c);
		return r.coin() ? -v : v;
	}

	// any encoding, sometimes with few bits set
	static u32 any(Rng& r) {
		const u64 x = r();
		if ((x >> 60) == 0) return u32((x & M) & (u64(M) << ((x >> 40) % nbits)));
		return u32(x) & M;
	}
	static double around_one(Rng& r) {
		const u64 x = r();
		const double m = 1.0 + std::ldexp(double(x >> 12), -52);
		const double v = std::ldexp(m, int((x >> 1) % 9) - 4);
		return (x & 1) ? -v : v;
	}
	static u32 special(Rng& r) {
		const u64 x = r();
		const int k = int((x >> 8) % 9) - 4;
		switch (x % 9) {
		case 0: return 0;
		case 1: return step(NaR, int((x >> 16) % 5) - 2);
		case 2: return step(u32(1) << (nbits - 2), k);
		case 3: return step(neg(u32(1) << (nbits - 2)), k);
		case 4: { const u32 v = u32(1 + (x >> 16) % 40 % maxpos); return ((x >> 1) & 1) ? neg(v) : v; }
		case 5: { const u32 v = u32(maxpos - (x >> 16) % 40 % maxpos); return ((x >> 1) & 1) ? neg(v) : v; }
		case 6: { const u32 v = from(std::ldexp(((x >> 1) & 1) ? -1.0 : 1.0, int((x >> 16) % u64(2 * S + 3)) - S - 1)); return ((x >> 2) & 1) ? step(v, k) : v; }
		case 7: { const u32 m = u32((u64(M) << ((x >> 16) % nbits)) & M); return step((x >> 1) & 1 ? m : (M ^ m), k); }
		default: return any(r);
		}
	}

	static constexpr int D = (nbits > es + 3u) ? int(nbits - 2u - es) : 1;   // significant bits near 1

	// a, b with a / b so close to a tie that the double quotient is the tie: q * b = a * 2^k + delta
	// with a small odd delta, solved for b modulo 2^k
	static bool hard_quotient(Rng& r, u32& a, u32& b) {
		if constexpr (D >= 3 && D <= 30) {
			for (int i = 0; i < 200; ++i) {
				const u64 q = (u64(1) << D) | (r.below(u64(1) << D)) | 1u;
				const int k = D + int(r.below(2));
				const i64 delta = (i64(r.below(8)) * 2 + 1) * (r.coin() ? 1 : -1);
				u64 inverse = q;
				for (int j = 0; j < 6; ++j) inverse *= 2 - q * inverse;
				const u64 bi = (u64(delta) * inverse) & ((u64(1) << k) - 1);
				if ((bi >> (D - 1)) != 1u) continue;
				const u64 ai = u64(i64(q * bi) - delta) >> k;
				if ((ai >> (D - 1)) != 1u) continue;
				const int m = int(r.below(1u << es)), n = int(r.below(1u << es));
				a = sign(r, from(std::ldexp(double(ai), k - 2 * D + 1 + m - n)));
				b = sign(r, from(std::ldexp(double(bi), 1 - D - n)));
				return true;
			}
		}
		return false;
	}

	// a with a root so close to a tie q that the double root is q: q * q = a * 2^k + delta, delta = 1 mod 8
	static bool hard_root(Rng& r, u32& a) {
		if constexpr (D >= 3 && D <= 30) {
			for (int i = 0; i < 200; ++i) {
				const i64 delta = 1 + 8 * (i64(r.below(9)) - 4);
				const int k = D + 1 + int(r.below(2));
				u64 m = 1;                                    // a square root of delta modulo 2^k, bit by bit
				for (int j = 3; j < k; ++j) if ((((m * m - u64(delta)) >> j) & 1u) != 0u) m |= u64(1) << (j - 1);
				if (r.coin()) m = 0 - m;
				if (r.coin()) m += u64(1) << (k - 1);
				m &= (u64(1) << k) - 1;
				m += u64(r.below(2)) << k;
				if ((m >> D) != 1u) continue;
				const u64 ai = u64(i64(m * m) - delta) >> k;
				if ((ai >> (D - 1)) == 0u) continue;
				const int h = es > 0 ? int(r.below(1u << (es - 1))) : 0;
				a = from(std::ldexp(double(ai), k - 2 * D + 2 * h));
				return true;
			}
		}
		return false;
	}

	// two encodings whose product is very close to a tie, or a quotient construction of the same
	static void product_tie(Rng& r, u32& a, u32& b, double& T) {
		if constexpr (nbits >= 5u && int(nbits) - 2 - int(es) >= 3) {
			if (r.below(4) == 0) {
				const auto p = near_tie_product<Stand<nbits, es>>(r);
				a = p.first.c; b = p.second.c;
				T = val(a) * val(b);
				a = sign(r, a); b = sign(r, b);
				return;
			}
		}
		for (;;) {
			T = tie_value(r);
			b = sign(r, positive(r));
			if (b != 0 && b != NaR) break;
		}
		a = step(from(T / val(b)), r.between(-2, 2));
		if (r.coin()) std::swap(a, b);
	}

	static u32 tiny(Rng& r) {
		switch (r.below(5)) {
		case 0: return 0;
		case 1: return sign(r, 1u);
		case 2: return sign(r, u32(1 + r.below(16)) & maxpos);
		case 3: return sign(r, from(std::ldexp(1.0, -r.between(1, S + 1))));
		default: return sign(r, from(std::ldexp(1.0 + double(r() >> 12) * 0x1p-52, -r.between(1, S + 1))));
		}
	}

	// b so that a + b is a tie, or one step of b from it
	static void sum_tie(Rng& r, u32& a, u32& b) {
		double T;
		switch (r.below(4)) {
		case 0: {                                   // a next to the tie: b is half a gap
			u32 c = positive(r);
			if (c >= maxpos) c = maxpos - 1;
			T = tie_of(c);
			a = step(c, int(r.below(2)));
			if (r.coin()) { a = neg(a); T = -T; }
			break;
		}
		case 1: {                                   // a of the tie's magnitude
			T = tie_value(r);
			a = from(T * std::ldexp(1.0 + double(r() >> 12) * 0x1p-52, r.between(-4, 3)) * (r.below(8) == 0 ? -1.0 : 1.0));
			break;
		}
		case 2: {                                   // a much smaller than the tie
			T = tie_value(r);
			a = from(T * std::ldexp(1.0 + double(r() >> 12) * 0x1p-52, -r.between(4, int(nbits) + 3)) * (r.coin() ? -1.0 : 1.0));
			break;
		}
		default: {
			T = tie_value(r);
			a = sign(r, positive(r));
			break;
		}
		}
		b = from(T - val(a));
		b = step(b, r.between(-1, 1));
		if (r.coin()) std::swap(a, b);
	}

	// operands for one operation; x is the operand of from_double
	static void operands(Kind kind, Op op, Rng& r, u32& a, u32& b, u32& c, u32& d, double& x) {
		switch (kind) {
		case uniform: {
			a = any(r); b = any(r); c = any(r); d = any(r);
			if (r.below(8) == 0) b = step(r.coin() ? a : neg(a), r.between(-7, 7));
			if (r.below(8) == 0) c = step(r.coin() ? a : neg(a), r.between(-7, 7));
			if (r.below(8) == 0) d = step(r.coin() ? c : neg(c), r.between(-7, 7));
			if (op == FROM_DOUBLE) {
				const u64 v = r();
				if (v & 1) x = std::bit_cast<double>(r());
				else x = std::bit_cast<double>(((v >> 1) & 1) << 63 | u64(1023 + r.between(-S - 3, S + 3)) << 52 | (r() >> 12));
			}
			return;
		}
		case one: {
			const double w = around_one(r);
			a = from(w); b = from(around_one(r)); c = from(around_one(r)); d = from(around_one(r));
			if (r.below(8) == 0) b = step(r.coin() ? a : neg(a), r.between(-7, 7));
			if (r.below(8) == 0) c = step(neg(a), r.between(-7, 7));
			if (op == SQRT && r.below(8) != 0) a = from(std::fabs(w));
			x = w;
			return;
		}
		case edge: {
			a = special(r); b = special(r); c = special(r); d = special(r);
			if (r.below(4) == 0) b = step(r.coin() ? a : neg(a), r.between(-2, 2));
			if (r.below(4) == 0) { c = r.coin() ? a : neg(a); d = r.coin() ? b : neg(b); d = step(d, r.between(-1, 1)); }
			if (op == FMA && r.below(4) == 0) c = step(neg(from(val(a) * val(b))), r.between(-1, 1));
			if (op == FROM_DOUBLE) {
				const u64 v = r();
				const u64 s = (v & 1) << 63;
				const u64 f = ((v >> 1) & 1) ? (r() >> 12) : (((v >> 2) & 1) ? u64(r.below(4)) : ((u64(1) << 52) - 1 - r.below(4)));
				switch ((v >> 8) % 5) {
				case 0: x = std::bit_cast<double>(s | u64(r.below(2048)) << 52 | f); break;   // every binade
				case 1: x = std::bit_cast<double>(s | (f >> r.below(52))); break;          // zero and subnormals
				case 2: x = std::bit_cast<double>(s | u64(2047) << 52 | (((v >> 3) & 1) ? f : 0)); break;   // infinity and NaN
				case 3: x = std::bit_cast<double>(s | u64(((v >> 3) & 1) ? 2046 - r.below(64) : 1 + r.below(64)) << 52 | f); break;
				default: {
					const double base = std::ldexp(1.0, (((v >> 3) & 1) ? S : -S) + r.between(-2, 2));
					x = std::bit_cast<double>(std::bit_cast<u64>(base) + u64(r.between(-3, 3))); if (v & 1) x = -x;
				}
				}
			}
			return;
		}
		case tie: default: break;
		}
		double T = 0;
		a = b = c = d = 0;
		switch (op) {
		case ADD: sum_tie(r, a, b); break;
		case SUB: sum_tie(r, a, b); b = neg(b); break;
		case MUL: product_tie(r, a, b, T); break;
		case DIV: {
			if (r.coin() && hard_quotient(r, a, b)) break;
			do { b = sign(r, positive(r)); } while (b == 0 || b == NaR);
			a = step(from(tie_value(r) * val(b)), r.between(-2, 2));
			break;
		}
		case SQRT: {
			if (r.coin() && hard_root(r, a)) break;
			const double q = tie_value(r);
			a = step(from(q * q), r.between(-2, 2));
			break;
		}
		case FMA: {
			const u64 way = r.below(4);
			if (way == 0) { product_tie(r, a, b, T); c = tiny(r); }
			else if (way == 1) {
				if (r.coin()) product_tie(r, a, b, T); else { a = sign(r, positive(r)); b = sign(r, positive(r)); }
				c = step(from(-(val(a) * val(b))), r.between(-1, 1));
			}
			else if (way == 2) {
				const double q = tie_value(r);
				a = sign(r, positive(r)); b = from(q / val(a) * std::ldexp(1.0 + double(r() >> 12) * 0x1p-52, r.between(-6, 2)));
				c = step(from(q - val(a) * val(b)), r.between(-1, 1));
			}
			else {                                   // c next to a tie, the product half a gap or near it
				u32 n = positive(r);
				if (n >= maxpos) n = maxpos - 1;
				c = step(n, int(r.below(2)));
				const double half = tie_of(n) - val(c);
				b = sign(r, positive(r));
				a = step(from(half / val(b)), r.between(-1, 1));
				if (r.coin()) { a = neg(a); c = neg(c); }
			}
			break;
		}
		case FMMA: {
			const u64 way = r.below(4);
			if (way == 0) { product_tie(r, a, b, T); c = tiny(r); d = r.coin() ? tiny(r) : sign(r, positive(r)); }
			else if (way == 1) {
				if (r.coin()) product_tie(r, a, b, T); else { a = sign(r, positive(r)); b = sign(r, positive(r)); }
				if (r.coin()) { c = step(a, r.between(-1, 1)); d = step(neg(b), r.between(-1, 1)); }
				else { c = from(-(val(a) * val(b))); d = step(u32(1) << (nbits - 2), r.between(-1, 1)); c = step(c, r.between(-1, 1)); }
			}
			else if (way == 2) {
				const double q = tie_value(r);
				a = sign(r, positive(r)); b = from(q / val(a) * std::ldexp(1.0 + double(r() >> 12) * 0x1p-52, r.between(-6, 2)));
				c = from(q - val(a) * val(b)); c = step(c, r.between(-1, 1));
				d = u32(1) << (nbits - 2);
				if (r.coin()) { d = sign(r, positive(r)); c = step(from((q - val(a) * val(b)) / val(d)), r.between(-1, 1)); }
			}
			else {                                   // two large and nearly equal terms next to a tie
				sum_tie(r, a, c);
				b = d = u32(1) << (nbits - 2);
				if (r.coin()) { b = step(b, 1); d = b; }
			}
			if (r.coin()) { std::swap(a, c); std::swap(b, d); }
			break;
		}
		case FROM_DOUBLE: {
			T = tie_value(r);
			switch (r.below(5)) {
			case 0: x = T; break;
			case 1: x = std::bit_cast<double>(std::bit_cast<u64>(T) + u64(r.between(-3, 3))); break;
			case 2: x = std::bit_cast<double>(std::bit_cast<u64>(T) ^ (u64(1) << r.below(52))); break;
			case 3: x = std::bit_cast<double>(std::bit_cast<u64>(val(sign(r, positive(r)))) + u64(r.between(-3, 3))); break;
			default: x = std::ldexp(T, r.between(-2, 2)); break;
			}
			break;
		}
		default: break;
		}
	}
};
