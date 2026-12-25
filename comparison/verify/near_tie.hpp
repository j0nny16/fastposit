#pragma once
// near_tie.hpp: operands whose result lies next to a tie, and dot products that an inaccurate sum gets wrong
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

// Two values whose product, between 2 and 4, is at most 4 units of its last bit from a tie. For 32 bits
// the product has more bits than a double, so only the rounding error of a double product tells the side
template<class P, class G>
std::pair<P, P> near_tie_product(G& g) {
	constexpr int S = int(P::nbits) - 2 - int(P::es);               // the bits of a significand between 1 and 2
	P two(2), next = two;
	++next;
	const int gap = std::ilogb(double(next) - 2.0) + 2 * S - 2;     // the gap of 2^gap units between posits there
	const std::uint64_t mask = (std::uint64_t(1) << gap) - 1;
	for (;;) {
		const std::uint64_t x = (std::uint64_t(1) << (S - 1)) | (g() & ((std::uint64_t(1) << (S - 1)) - 1)) | 1u;
		std::uint64_t inverse = x;                                  // modulo 2^64, by Newton
		for (int i = 0; i < 6; ++i) inverse *= 2 - x * inverse;
		const std::uint64_t y = (((mask + 1) / 2 + g() % 9 - 4) * inverse) & mask;
		if ((y >> (S - 1)) != 1u || ((x * y) >> (2 * S - 1)) == 0u) continue;
		return { P(std::ldexp(double(x), 1 - S)), P(std::ldexp(double(y), 1 - S)) };
	}
}

// Two values between 1 and 2 whose quotient is so close to a tie that a division with twice their bits is needed to
// see the side: x 2^S = T y + r for an odd T, twice the tie, and a tiny r
template<class P, class G>
std::pair<P, P> near_tie_quotient(G& g) {
	constexpr int S = int(P::nbits) - 2 - int(P::es);
	const std::uint64_t one = std::uint64_t(1) << (S - 1), mask = 2 * one - 1;
	for (;;) {
		const std::uint64_t T = 2 * (one | (g() & (one - 1))) + 1;
		std::uint64_t inverse = T;
		for (int i = 0; i < 6; ++i) inverse *= 2 - T * inverse;
		const std::uint64_t r = 2 * (g() % 4) - 3;                  // -3, -1, 1 or 3
		const std::uint64_t y = ((0 - r) * inverse) & mask, x = (T * y + r) >> S;
		if (y < one || x < one || x > mask) continue;
		return { P(std::ldexp(double(x), 1 - S)), P(std::ldexp(double(y), 1 - S)) };
	}
}

// A value between 1 and 4 whose square root is that close to a tie: a square root of -r modulo a power of two
template<class P, class G>
P near_tie_root(G& g) {
	constexpr int S = int(P::nbits) - 2 - int(P::es);
	for (;;) {
		const std::uint64_t most = (g() & 1) ? 1 : std::min<std::uint64_t>(32, std::uint64_t(1) << (S - 3));
		const std::uint64_t r = 8 * (g() % (2 * most + 1)) - 8 * most - 1, modulus = std::uint64_t(1) << (S + 2);     // -r = 1 modulo 8 has roots
		std::uint64_t T = 1;
		for (int i = 3; i < S + 2; ++i) if (((T * T + r) >> i) & 1) T += std::uint64_t(1) << (i - 1);
		if (g() & 1) T = 0 - T;
		if (g() & 1) T += modulus / 2;
		T &= modulus / 2 - 1;
		if (T >> S != 1u) continue;
		const double x = std::ldexp(double(T * T + r), -2 * S);
		const P p(x);
		if (double(p) == x) return p;
	}
}

// a . b = v + half the gap to the next posit + something tiny, of either sign or absent. Only the tiny
// term decides the rounding, and it hides behind larger terms that cancel. In every third case a
// product near a tie takes the place of the three. Zeros fill up to K terms.
template<class P, class G>
void near_tie(G& g, std::size_t K, std::vector<P>& a, std::vector<P>& b) {
	constexpr int M = int(P::nbits - 2) << P::es;                   // the scale of maxpos
	std::normal_distribution<double> normal;
	const auto between = [&](int lo, int hi) { return hi <= lo ? lo : lo + int(g() % std::uint64_t(hi - lo + 1)); };
	const auto power = [](int e) { return P(std::ldexp(1.0, e)); };
	std::vector<std::pair<P, P>> terms;
	const auto product = [&](int e, bool negative) {                // 2^e as a product, each factor an exact posit
		e = std::clamp(e, -M, M);
		const int x = e / 2;
		terms.emplace_back(negative ? -power(x) : power(x), power(e - x));
	};
	P v(normal(g)), next;
	if (v.isnar() || v.iszero()) v = P(1);
	next = v; ++next;
	const double gap = std::fabs(double(next) - double(v));
	const int tie = std::ilogb(gap) - 1;
	const int tiny = between(-M, tie - 1);
	if (g() % 3 == 0) terms.push_back(near_tie_product<P>(g));
	else {
		terms.emplace_back(v, P(1));
		product(tie, double(next) < double(v));
		if (g() % 5 != 0) product(tiny, g() % 2 != 0);
	}
	if (g() % 2 != 0) { const int e = between(tiny, tie); product(e, false); product(e, true); }   // larger than the tiny term
	if (g() % 2 != 0) { const int e = between(0, M); product(e, false); product(e, true); }        // larger than v
	while (terms.size() < K) terms.emplace_back(P(0), P(normal(g)));
	std::shuffle(terms.begin(), terms.end(), g);
	a.clear(); b.clear();
	for (const auto& t : terms) { a.push_back(t.first); b.push_back(t.second); }
}
