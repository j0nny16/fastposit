// batch.cpp: the vectorized dot products of batch/products.hpp against the quire, entry by entry.
// verify.cpp holds the quire against upstream's.
//   usage: batch [seconds per configuration = 1] [threads=20] [8|16|32]
// Shapes, operand layouts and value distributions are random; the distributions include NaR, zeros, the
// whole range of encodings and values with few bits, whose sums often are ties. Some cases are made on purpose: sums
// next to a tie, sums whose terms cancel until only what the rounding errors have left remains, the largest sums there
// are. And the steps that decide whether a native sum is good enough are held against their definitions.
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include <universal/number/posit/posit.hpp>
#include <universal/number/posit/batch/dot.hpp>
#include <universal/number/posit/fdp.hpp>
#include "near_tie.hpp"

using namespace sw::universal;
using u64 = std::uint64_t;
static unsigned g_threads = 20;
static std::atomic<u64> g_failures{0};

template<unsigned nbits, unsigned es, typename bt> struct Random {
	using P = posit<nbits, es, bt>;
	std::mt19937_64 g;
	explicit Random(u64 seed) : g(seed) {}
	std::size_t below(std::size_t n) { return std::size_t(g() % n); }
	double normal() { return std::normal_distribution<double>()(g); }
	// kinds: 0 any encoding, 1 normal, 2 normal with zeros, 3 small integers, 4 wide magnitudes, 5 few encodings, 6 with NaR, 7 zeros,
	// 8 next to 0, 9 next to maxpos, 10 maxpos
	P value(unsigned kind) {
		P x; x.setbits(g());
		switch (kind) {
		case 0: if (x.isnar()) x = P(1); return x;
		case 1: return P(normal());
		case 2: return below(3) ? P(normal() * 0.3) : P(0);
		case 3: return P(double(int(below(9)) - 4));
		case 4: return P(normal() * std::exp2(double(int(below(40)) - 20)));
		case 5: return P(std::exp2(double(int(below(5)) - 2)) * (below(2) ? 1.5 : -1.0));
		case 7: return P(0);
		case 8: x.setbits(1 + below(4)); return below(2) ? x : -x;
		case 9: case 10: x.setbits((u64(1) << (nbits - 1)) - 1 - (kind == 9 ? below(3) : 0u)); return below(2) ? x : -x;
		default: if (below(300) == 0) x.setnar(); else x = P(normal()); return x;
		}
	}
	unsigned kind() { return unsigned(below(8)); }
	// values of one kind; every third time most of them are zero
	void fill(std::vector<P>& x, unsigned kind) {
		static constexpr double densities[] = { 0.5, 0.1, 0.02 };
		const double density = below(3) ? 1.0 : densities[below(3)];
		for (auto& e : x) e = density == 1.0 || double(g() >> 11) * 0x1p-53 < density ? value(kind) : P(0);
	}
};

// Whether a sum is settled by its error bound, against the definition: both ends of the interval round to the result
template<unsigned nbits, unsigned es, typename bt, typename Real>
static void decisions(Random<nbits, es, bt>& r) {
	using P = posit<nbits, es, bt>;
	constexpr std::size_t n = 256;
	alignas(32) Real s[n], e[n];
	alignas(32) P result[n];
	std::uint8_t open[n / 8];
	for (std::size_t i = 0; i < n; ++i) {
		P x = r.value(r.below(2) ? 0u : 1u), next = x;
		++next;
		const double v = double(x), gap = next.isnar() ? std::fabs(v) : std::fabs(double(next) - v);
		// close to a posit, to the number halfway to the next one, or anywhere
		const double noise = r.normal() * std::exp2(-double(r.below(30)));
		const double at = r.below(20) == 0 ? 0.0 : r.below(3) == 0 ? v + gap * 0.5 * (1.0 + noise) : r.below(2) ? v + gap * noise : v * (1.0 + noise);
		s[i] = Real(at);
		if (!std::isfinite(s[i]) || (s[i] != Real(0) && std::fabs(s[i]) < std::numeric_limits<Real>::min() * Real(1 << 24))) s[i] = Real(1);
		e[i] = Real(r.below(10) == 0 ? 0.0 : gap * std::fabs(r.normal()) * std::exp2(-double(r.below(r.below(2) ? 4 : 40))));
	}
	const auto check = [&](const char* what, double v, double bound, const P& got) {
		const P low(posit_batch::add_to_odd(v, -bound)), high(posit_batch::add_to_odd(v, bound));
		if ((low.encoding() != got.encoding() || high.encoding() != got.encoding()) && g_failures++ < 20)
			std::printf("FAIL posit<%u,%u> %s: %a +- %a settled as %llx, but %llx to %llx\n", nbits, es, what, v, bound, (unsigned long long)got.encoding(), (unsigned long long)low.encoding(), (unsigned long long)high.encoding());
	};
	const Real row = Real(std::exp2(double(int(r.below(9)) - 4)));
	for (std::size_t i = 0; i < n; ++i) e[i] /= row;
	posit_batch::round_row<nbits, es>(s, e, row, n, result, open);
	for (std::size_t i = 0; i < n; ++i) if (((open[i / 8] >> (i % 8)) & 1u) == 0u) check("round_row", double(s[i]), double(e[i]) * double(row), result[i]);
	if constexpr (std::is_same_v<Real, double>) for (std::size_t i = 0; i < n; ++i) {
		posit_sums::code code = 0;
		const double m = e[i] * 0x1p53;
		if (posit_sums::settled<nbits, es>(s[i], m, code)) { P p; p.setbits(code); check("settled", s[i], e[i], p); }
		// two doubles and an error
		posit_batch::expansion x{ s[i], e[(i + 1) % n] * 0x1p-8, e[i] };
		x.lo = posit_batch::add_exactly(x.hi, x.lo);
		const auto ends = [&](const P& got) {
			const double low = x.lo - x.error, high = x.lo + x.error;      // rounded by far less than settle() allows for
			const P a(posit_batch::add_to_odd(x.hi, low)), b(posit_batch::add_to_odd(x.hi, high));
			if ((a.encoding() != got.encoding() || b.encoding() != got.encoding()) && g_failures++ < 20)
				std::printf("FAIL posit<%u,%u> settle: %a + %a +- %a as %llx, but %llx to %llx\n", nbits, es, x.hi, x.lo, x.error, (unsigned long long)got.encoding(), (unsigned long long)a.encoding(), (unsigned long long)b.encoding());
		};
		P p;
		if (posit_batch::settle(x, p)) ends(p);
		if (posit_sums::settle<nbits, es>({ x.hi, x.lo, x.error }, code)) { p.setbits(code); ends(p); }
	}
	// the range of an array: its largest magnitude, and a unit that all values are multiples of
	std::vector<P> x(r.below(100));
	const unsigned kind = r.kind();
	r.fill(x, kind);
	const posit_batch::extent range = posit_batch::extent_of(x.data(), x.size());
	double largest = 0.0;
	bool multiples = true, nar = false;
	for (const P& p : x) {
		if (p.isnar()) { nar = true; continue; }
		largest = std::max(largest, std::fabs(double(p)));
		if (!p.iszero()) multiples = multiples && std::fmod(double(p), range.unit) == 0.0;      // exact
	}
	if ((range.largest != (nar ? std::numeric_limits<double>::infinity() : largest) || !multiples) && g_failures++ < 20)
		std::printf("FAIL posit<%u,%u> extent_of: %zu numbers of kind %u, largest %g, not %g, unit %g\n", nbits, es, x.size(), kind, range.largest, largest, range.unit);
}

template<unsigned nbits, unsigned es, typename bt, typename Real>
static void one(Random<nbits, es, bt>& r, posit_batch::statistics& count) {
	using P = posit<nbits, es, bt>;
	const std::size_t rows = 1 + r.below(r.below(2) ? 6 : 110), columns = 1 + r.below(r.below(2) ? 9 : 50);
	const bool large = r.below(12) == 0, addend = r.below(2) != 0;
	const std::size_t K = large ? 1 + r.below(1500) : r.below(8) == 0 ? r.below(5) : (r.below(12) == 0 ? 500 + r.below(700) : 1 + r.below(90));
	const unsigned ka = r.kind(), kb = r.kind(), kc = r.below(4) ? r.kind() : 8u;
	// a: rows by K, or its transpose, or overlapping patches with a step
	std::vector<std::ptrdiff_t> ar(rows), ac(K), br(columns), bc(K), cr(rows);
	std::size_t na = 1, nb = 1;
	auto layout = [&](std::vector<std::ptrdiff_t>& row, std::vector<std::ptrdiff_t>& column, std::size_t& n) {
		std::size_t style = r.below(3);
		const std::size_t R = row.size();
		for (std::size_t i = 0; i < R; ++i) row[i] = std::ptrdiff_t(style == 0 ? i * K : style == 1 ? i : 3 * i);
		for (std::size_t k = 0; k < K; ++k) column[k] = std::ptrdiff_t(style == 0 ? k : style == 1 ? k * R : k + (k / 5) * 7);
		n = std::size_t(row[R - 1] + (K ? column[K - 1] : 0)) + 1;
		return style;
	};
	layout(ar, ac, na);
	std::size_t style_b = layout(br, bc, nb);
	std::vector<P> a(na), b(nb), c(columns);
	r.fill(a, ka);
	r.fill(b, kb);
	r.fill(c, kc);
	// every fourth time all rows and columns, up to their signs, are two vectors whose product is close to a tie
	const bool close = K >= 7 && r.below(4) == 0;
	if (close) {
		std::vector<P> x, y;
		style_b = 0;
		near_tie(r.g, K, x, y);
		for (auto& e : a) e = P(0);
		for (auto& e : b) e = P(0);
		for (std::size_t i = 0; i < rows; ++i) { ar[i] = std::ptrdiff_t(i * K); }
		for (std::size_t j = 0; j < columns; ++j) { br[j] = std::ptrdiff_t(j * K); }
		for (std::size_t k = 0; k < K; ++k) ac[k] = bc[k] = std::ptrdiff_t(k);
		na = rows * K; nb = columns * K;
		a.resize(na); b.resize(nb);
		for (std::size_t i = 0; i < rows; ++i) for (std::size_t k = 0; k < K; ++k) a[i * K + k] = i % 2 ? -x[k] : x[k];
		for (std::size_t j = 0; j < columns; ++j) for (std::size_t k = 0; k < K; ++k) b[j * K + k] = j % 3 ? y[k] : -y[k];
		for (auto& e : c) e = P(0);
	}
	// every sixth time the terms cancel, except for a few that may be so small that a native sum loses them: it is 0, or anything
	// far below minpos, and only its error bound tells that the exact sum is another number
	else if (K >= 3 && r.below(6) == 0) {
		style_b = 0;
		na = rows * K; nb = columns * K;
		a.assign(na, P(0)); b.assign(nb, P(0));
		std::vector<std::size_t> order(K);
		for (std::size_t k = 0; k < K; ++k) { order[k] = k; ac[k] = bc[k] = std::ptrdiff_t(k); }
		for (std::size_t k = K; k > 1; --k) std::swap(order[k - 1], order[r.below(k)]);
		for (std::size_t i = 0; i < rows; ++i) ar[i] = std::ptrdiff_t(i * K);
		for (std::size_t j = 0; j < columns; ++j) br[j] = std::ptrdiff_t(j * K);
		const std::size_t few = std::min<std::size_t>(K, 1 + r.below(4));
		const auto small = [&] { P x; x.setbits(1 + r.below(r.below(2) ? 3 : 40)); return r.below(2) ? x : -x; };
		static constexpr unsigned kinds[] = { 0u, 4u, 9u, 10u };
		const unsigned most = kinds[r.below(4)];
		// In any order, or sorted: all of one sign first, then the few, then the others, which makes the partial sums as large as they
		// get. Or the few, the ones of one sign and the others: then every fourth term, and every eighth, make a small sum, too
		const std::size_t style = r.below(3), pairs = (K - few) / 2, p8 = pairs >= 8 ? pairs / 8 * 8 : pairs;
		const bool sorted = style != 0;
		if (style == 1) {
			for (std::size_t t = 0; t < few; ++t) order[t] = pairs + t;
			for (std::size_t t = 0; t < pairs; ++t) { order[few + 2 * t] = t; order[few + 2 * t + 1] = K - 1 - t; }
		}
		else if (style == 2) {
			for (std::size_t t = 0; t < few; ++t) order[t] = t;
			for (std::size_t t = 0; t < pairs; ++t) {
				order[few + 2 * t] = t < p8 ? few + t : few + 2 * t;
				order[few + 2 * t + 1] = t < p8 ? few + p8 + t : few + 2 * t + 1;
			}
		}
		const auto value = [&] { const P x = r.value(most); return sorted ? abs(x) : x; };
		for (std::size_t t = 0; t < few; ++t) {
			for (std::size_t i = 0; i < rows; ++i) a[i * K + order[t]] = small();
			for (std::size_t j = 0; j < columns; ++j) b[j * K + order[t]] = small();
		}
		for (std::size_t t = few; t + 1 < K; t += 2) {
			for (std::size_t i = 0; i < rows; ++i) { const P x = value(); a[i * K + order[t]] = x; a[i * K + order[t + 1]] = -x; }
			for (std::size_t j = 0; j < columns; ++j) b[j * K + order[t]] = b[j * K + order[t + 1]] = value();
		}
		for (auto& e : c) e = r.below(2) ? small() : P(0);
	}
	// The first row, and every third one, with every column: up to 8 terms, each of which leaves as little as it can of the sum of the
	// others, until that is as small as the rounding errors of a native sum. The last one leaves any part of it
	else if (!large && K >= 10 && r.below(3) == 0) {
		style_b = 0;
		na = rows * K; nb = columns * K;
		a.resize(na); b.resize(nb);
		constexpr int M = int(nbits - 2) << es;                      // the scale of maxpos
		const int top = int(r.below(std::size_t(3 * M / 2 + 1))) - M / 2, wide = 1 + int(r.below(std::size_t(std::min(M, 40))));
		const auto value = [&] { return P(r.normal() * std::exp2(double(top - int(r.below(std::size_t(wide)))))); };
		for (auto& e : a) e = value();
		for (auto& e : b) e = value();
		for (auto& e : c) e = value();
		std::vector<std::size_t> order(K);
		for (std::size_t k = 0; k < K; ++k) { order[k] = k; ac[k] = bc[k] = std::ptrdiff_t(k); }
		for (std::size_t k = K; k > 1; --k) std::swap(order[k - 1], order[r.below(k)]);
		for (std::size_t i = 0; i < rows; ++i) ar[i] = std::ptrdiff_t(i * K);
		for (std::size_t j = 0; j < columns; ++j) br[j] = std::ptrdiff_t(j * K);
		const std::size_t steps = 1 + r.below(8);
		std::vector<double> hi(columns, 0.0), lo(columns, 0.0);      // what is left: far more digits than the check needs
		const auto add = [&](std::size_t j, double x, double y) {
			const double p = x * y;
			lo[j] += posit_batch::add_exactly(hi[j], p);
			lo[j] += posit_batch::add_exactly(hi[j], std::fma(x, y, -p));
		};
		for (std::size_t j = 0; j < columns; ++j) {
			if (addend) hi[j] = double(c[j]);
			for (std::size_t t = steps; t < K; ++t) add(j, double(a[order[t]]), double(b[j * K + order[t]]));
		}
		for (std::size_t t = 0; t < steps; ++t) {
			const double first = hi[0] + lo[0], scale = std::exp2(double(first == 0.0 ? 0 : std::clamp(std::ilogb(first), -M, M)));
			a[order[t]] = P(scale);
			const double noise = t + 1 == steps ? std::exp2(-double(r.below(nbits))) : 0.0;
			for (std::size_t j = 0; j < columns; ++j) {
				const P rest = P(-(hi[j] + lo[j]) / scale * (1.0 + noise * r.normal()));
				b[j * K + order[t]] = rest;
				add(j, scale, double(rest));
			}
		}
		for (std::size_t i = 3; i < rows; i += 3) for (std::size_t k = 0; k < K; ++k) a[i * K + k] = a[k];
	}
	// The addend lies half a step next to a tie, and what else there is, is as small as the last bit of the native sum: it comes in
	// several blocks of terms, each of which rounds the sum
	else if (!large && addend && K > 300 && r.below(2)) {
		style_b = 0;
		na = rows * K; nb = columns * K;
		a.assign(na, P(0)); b.assign(nb, P(0));
		for (std::size_t k = 0; k < K; ++k) ac[k] = bc[k] = std::ptrdiff_t(k);
		for (std::size_t i = 0; i < rows; ++i) ar[i] = std::ptrdiff_t(i * K);
		for (std::size_t j = 0; j < columns; ++j) br[j] = std::ptrdiff_t(j * K);
		constexpr int M = int(nbits - 2) << es;
		const double size = std::exp2(double(int(r.below(std::size_t(M))) - M / 4));
		std::vector<double> half(columns), unit(columns);
		for (std::size_t j = 0; j < columns; ++j) {
			c[j] = P(size * r.normal());
			P next = c[j]; ++next;
			half[j] = next.isnar() ? 0.0 : 0.5 * (double(next) - double(c[j]));
			unit[j] = std::fabs(double(c[j])) * double(std::numeric_limits<Real>::epsilon());
		}
		const auto root = [&](double x) { return x > 0.0 ? std::exp2(double(std::clamp(std::ilogb(x) / 2, -M, M))) : 1.0; };
		const std::size_t at = r.below(256);
		const double large_factor = root(half[0]);
		std::vector<std::size_t> places;
		for (std::size_t k0 = 0; k0 < K; k0 += 256) for (std::size_t n = 1 + r.below(3); n > 0; --n) places.push_back(k0 + r.below(std::min<std::size_t>(K - k0, 256)));
		for (std::size_t i = 0; i < rows; ++i) for (std::size_t k : places) a[i * K + k] = P(root(unit[0]) * (1.0 + double(r.below(4)) * 0.25));
		for (std::size_t j = 0; j < columns; ++j) for (std::size_t k : places) b[j * K + k] = P(unit[j] * r.normal() / double(a[k]));
		for (std::size_t i = 0; i < rows; ++i) a[i * K + at] = P(large_factor);
		for (std::size_t j = 0; j < columns; ++j) b[j * K + at] = P(half[j] / large_factor);
	}
	// the largest sums there are: all values next to maxpos, or next to another one, and all products of one sign
	else if (large) {
		const auto close_to = [&](std::vector<P>& x) {
			const u64 most = (u64(1) << (nbits - 1)) - 1, top = r.below(2) ? most : 4 + r.below(std::size_t(most - 4));
			const std::size_t some = 1 + r.below(3);
			for (P& p : x) p.setbits(top - r.below(some));
		};
		close_to(a); close_to(b); close_to(c);
	}
	const std::size_t out_step = 1 + r.below(2);
	for (std::size_t i = 0; i < rows; ++i) cr[i] = std::ptrdiff_t(i * columns * out_step);
	P mark; mark.setbits(0x55);
	std::vector<P> out(rows * columns * out_step, mark);

	std::vector<Real> da(na);
	const posit_batch::extent range_a = posit_batch::extent_of(a.data(), na), range_b = posit_batch::extent_of(b.data(), nb);
	posit_batch::decode(a.data(), na, da.data());
	const posit_batch::products<nbits, es, bt, Real> p({ b.data(), br.data(), bc.data() }, range_b, columns, K, addend ? c.data() : nullptr);
	const std::size_t cut = r.below(rows + 1);
	p.run({ da.data(), ar.data(), ac.data() }, range_a, 0, cut, { out.data(), cr.data(), std::ptrdiff_t(out_step) }, &count);
	p.run({ da.data(), ar.data(), ac.data() }, range_a, cut, rows, { out.data(), cr.data(), std::ptrdiff_t(out_step) }, &count);

	for (std::size_t i = 0; i < rows; ++i) for (std::size_t j = 0; j < columns; ++j) {
		quire<P> q;
		if (addend) q = c[j]; else q = P(0);
		for (std::size_t k = 0; k < K; ++k) q += quire_mul(a[std::size_t(ar[i] + ac[k])], b[std::size_t(br[j] + bc[k])]);
		const P want = quire_resolve(q), got = out[std::size_t(cr[i]) + j * out_step];
		if (want.encoding() != got.encoding() && g_failures++ < 20)
			std::printf("FAIL posit<%u,%u> %s rows %zu columns %zu K %zu kinds %u %u %u: (%zu,%zu) quire %llx batch %llx\n", nbits, es, sizeof(Real) == 4 ? "float" : "double",
				rows, columns, K, ka, kb, kc, i, j, (unsigned long long)want.encoding(), (unsigned long long)got.encoding());
		if (out_step == 2 && out[std::size_t(cr[i]) + j * out_step + 1].encoding() != mark.encoding() && g_failures++ < 20) std::printf("FAIL: wrote between the columns\n");
	}

	auto compare = [&](const char* what, const std::vector<P>& again) {
		for (std::size_t i = 0; i < out.size(); ++i) if (again[i].encoding() != out[i].encoding() && g_failures++ < 20)
			std::printf("FAIL posit<%u,%u> %s: rows %zu columns %zu K %zu kinds %u %u %u: element %zu\n", nbits, es, what, rows, columns, K, ka, kb, kc, i);
	};
	if (!addend) {	// a few of them as dot products, and the products of one row as a sum
		for (unsigned n = 0; n < 4; ++n) {
			const std::size_t i = r.below(rows), j = r.below(columns);
			std::vector<P> x(K), y(K);
			for (std::size_t k = 0; k < K; ++k) { x[k] = a[std::size_t(ar[i] + ac[k])]; y[k] = b[std::size_t(br[j] + bc[k])]; }
			const P want = out[std::size_t(cr[i]) + j * out_step];
			const auto same = [&](const char* what, const P& got, const P& expected) {
				if (got.encoding() != expected.encoding() && g_failures++ < 20)
					std::printf("FAIL posit<%u,%u> %s: K %zu kinds %u %u: %llx instead of %llx\n", nbits, es, what, K, ka, kb, (unsigned long long)got.encoding(), (unsigned long long)expected.encoding());
			};
			same("fdp", posit_batch::fdp(K, x.data(), y.data()), want);
			same("fdp of vectors", fdp(x, y), want);
			quire<P> q;
			q = P(0);
			for (const P& e : x) q += e;
			same("fused_sum", posit_batch::fused_sum(K, x.data()), quire_resolve(q));
		}
	}
	{	// packed block by block
		std::vector<P> again(out.size(), mark);
		posit_batch::multiply<nbits, es, bt, Real>({ da.data(), ar.data(), ac.data() }, range_a, rows, { b.data(), br.data(), bc.data() }, range_b, columns, K, addend ? c.data() : nullptr,
			{ again.data(), cr.data(), std::ptrdiff_t(out_step) });
		compare("multiply", again);
	}
	{	// transposed: neighbouring rows, whose results go out column by column
		std::vector<std::ptrdiff_t> tr(rows);
		for (std::size_t i = 0; i < rows; ++i) tr[i] = std::ptrdiff_t(i);
		std::vector<P> turned(rows * columns), again(out.size(), mark);
		p.run({ da.data(), ar.data(), ac.data() }, range_a, 0, rows, { turned.data(), tr.data(), std::ptrdiff_t(rows) });
		for (std::size_t i = 0; i < rows; ++i) for (std::size_t j = 0; j < columns; ++j) again[std::size_t(cr[i]) + j * out_step] = turned[j * rows + i];
		compare("transposed", again);
	}
	if (style_b == 1) {	// b(j, k) = b[j + ac'(k)]: the columns j are neighbours, a line of n = columns
		std::vector<P> padded(b); padded.resize(nb + 8, P(1));
		std::vector<Real> db(padded.size());
		posit_batch::decode(padded.data(), padded.size(), db.data());
		// c per row here: rows and columns change places, so the addend is left out unless it is one number
		const std::vector<P> same(rows, addend ? c[0] : P(0));
		const posit_batch::line_products<nbits, es, bt, Real> q({ a.data(), ar.data(), ac.data() }, range_a, rows, K, columns, addend ? same.data() : nullptr);
		using Line = typename posit_batch::line_products<nbits, es, bt, Real>::line;
		const std::size_t first = r.below(3) ? 0 : r.below(K + 1), last = r.below(3) ? K : first + r.below(K - first + 1);
		const Line lines[2] = { { 0, 0, K, 0 }, { 0, first, last, std::ptrdiff_t(rows * columns) } };
		std::vector<P> again(2 * rows * columns);
		q.run(db.data(), bc.data(), range_b, lines, 2, again.data(), std::ptrdiff_t(columns), &count);
		for (std::size_t l = 0; l < 2; ++l) for (std::size_t i = 0; i < rows; ++i) for (std::size_t j = 0; j < columns; ++j) {
			quire<P> e;
			if (addend) e = c[0]; else e = P(0);
			for (std::size_t k = lines[l].first; k < lines[l].last; ++k) e += quire_mul(a[std::size_t(ar[i] + ac[k])], b[std::size_t(br[j] + bc[k])]);
			const P want = quire_resolve(e), got = again[(l * rows + i) * columns + j];
			if (want.encoding() != got.encoding() && g_failures++ < 20)
				std::printf("FAIL posit<%u,%u> %s line: rows %zu columns %zu K %zu terms %zu..%zu kinds %u %u: (%zu,%zu) quire %llx batch %llx\n", nbits, es, sizeof(Real) == 4 ? "float" : "double",
					rows, columns, K, lines[l].first, lines[l].last, ka, kb, i, j, (unsigned long long)want.encoding(), (unsigned long long)got.encoding());
		}
	}

	// the terms in portions, on several objects that are merged
	if constexpr (std::is_same_v<Real, double>) if (!addend) {
		using Sums = posit_batch::product_sums<nbits, es, bt>;
		std::vector<std::unique_ptr<Sums>> parts;
		for (std::size_t p = 0, n = 1 + r.below(3); p < n; ++p) parts.push_back(std::make_unique<Sums>(rows, columns));
		for (std::size_t k = 0; k < K; ) {
			const std::size_t n = std::min<std::size_t>(K - k, 1 + r.below(r.below(2) ? 20 : 700));
			std::vector<P> pa, pb;     // the ranges of this portion only
			for (std::size_t t = k; t < k + n; ++t) {
				for (std::size_t i = 0; i < rows; ++i) pa.push_back(a[std::size_t(ar[i] + ac[t])]);
				for (std::size_t j = 0; j < columns; ++j) pb.push_back(b[std::size_t(br[j] + bc[t])]);
			}
			parts[r.below(parts.size())]->add({ da.data(), ar.data(), ac.data() + k }, posit_batch::extent_of(pa.data(), pa.size()), { b.data(), br.data(), bc.data() + k }, posit_batch::extent_of(pb.data(), pb.size()), n);
			k += n;
		}
		while (parts.size() > 1) { parts[0]->merge(*parts.back()); parts.pop_back(); }
		std::vector<P> again(out.size(), mark);
		parts[0]->round({ again.data(), cr.data(), std::ptrdiff_t(out_step) }, [&](std::size_t i, std::size_t j) {
			std::vector<P> x(K), y(K);
			for (std::size_t k = 0; k < K; ++k) { x[k] = a[std::size_t(ar[i] + ac[k])]; y[k] = b[std::size_t(br[j] + bc[k])]; }
			posit_batch::exact_sum<nbits, es, bt> sum;
			const std::size_t cut2 = r.below(K + 1);
			sum.add(cut2, x.data(), 1, y.data(), 1);
			sum.add(K - cut2, x.data() + cut2, 1, y.data() + cut2, 1);
			P result;
			if (sum.round(result)) return result;
			quire<P> q;
			for (std::size_t k = 0; k < K; ++k) q += quire_mul(x[k], y[k]);
			return quire_resolve(q);
		});
		compare("portions", again);
	}
}

// Single sums of products whose large terms cancel, and what remains is as small as the rounding errors: neighbors in memory,
// with steps, and of vectors
template<unsigned nbits, unsigned es, typename bt>
static void sums(Random<nbits, es, bt>& r) {
	using P = posit<nbits, es, bt>;
	for (unsigned repeat = 0; repeat < 10; ++repeat) {
		const std::size_t n = r.below(4) ? 1 + r.below(60) : 1 + r.below(1500);
		std::vector<P> x(n), y(n);
		if (n >= 7 && r.below(4) == 0) near_tie(r.g, n, x, y);
		else {
			// some terms, then large ones of one sign, then the same with the other one. A sum of every fourth term, or eighth, is small, too
			static constexpr unsigned kinds[] = { 0u, 1u, 4u, 9u, 10u };
			const unsigned most = kinds[r.below(5)];
			const std::size_t few = std::min<std::size_t>(n, r.below(6)), pairs = n - few >= 16u ? (n - few) / 16u * 8u : (n - few) / 2u;
			const int down = int(r.below(64));
			const auto small = [&] { return r.below(4) == 0 ? r.value(8u) : P(r.normal() * std::exp2(-double(r.below(2) ? down : int(r.below(40))))); };
			for (std::size_t t = 0; t < few; ++t) { x[t] = small(); y[t] = small(); }
			for (std::size_t t = 0; t < pairs; ++t) {
				const P u = abs(r.value(most)), v = abs(r.value(most));
				x[few + t] = u; x[few + pairs + t] = -u;
				y[few + t] = y[few + pairs + t] = v;
			}
			if (r.below(3) == 0) for (std::size_t k = n; k > 1; --k) { const std::size_t at = r.below(k); std::swap(x[k - 1], x[at]); std::swap(y[k - 1], y[at]); }
			if (r.below(2)) std::swap(x, y);
		}
		quire<P> q, total;
		q = P(0); total = P(0);
		for (std::size_t k = 0; k < n; ++k) { q += quire_mul(x[k], y[k]); total += x[k]; }
		const auto same = [&](const char* what, const P& got, const quire<P>& exact) {
			const P want = quire_resolve(exact);
			if (got.encoding() != want.encoding() && g_failures++ < 20)
				std::printf("FAIL posit<%u,%u> %s of %zu terms: %llx instead of %llx\n", nbits, es, what, n, (unsigned long long)got.encoding(), (unsigned long long)want.encoding());
		};
		std::vector<P> x2(2 * n, P(1)), y3(3 * n, P(1));             // the numbers between are none of its business
		for (std::size_t k = 0; k < n; ++k) { x2[2 * k] = x[k]; y3[3 * k] = y[k]; }
		same("fdp", posit_batch::fdp(n, x.data(), y.data()), q);
		same("fdp with steps", posit_batch::fdp(n, x2.data(), 2u, y3.data(), 3u), q);
		same("fdp of vectors", fdp(x, y), q);
		same("fused_sum", posit_batch::fused_sum(n, x.data()), total);
		same("fused_sum with steps", posit_batch::fused_sum(n, x2.data(), 2u), total);
	}
}

// Patches of images times values of which many are zero: the gradient of a filter's weights
template<unsigned nbits, unsigned es, typename bt>
static void sparse(Random<nbits, es, bt>& r, posit_batch::statistics& count) {
	using P = posit<nbits, es, bt>;
	using Sums = posit_batch::product_sums<nbits, es, bt>;
	auto fail = [](const char* what, std::size_t n, std::size_t at) { if (g_failures++ < 20) std::printf("FAIL posit<%u,%u> %s: n %zu, element %zu\n", nbits, es, what, n, at); };

	{	// which ones are not zero
		const std::size_t n = r.below(r.below(4) ? 60 : 700), before = r.below(5);
		std::vector<P> x(before + n), found(n + 8);
		r.fill(x, r.kind());
		std::vector<std::int32_t> place(std::max<std::size_t>(n, 8)), places(n + 8);
		for (auto& e : place) e = std::int32_t(r.below(100000));
		const std::int32_t base = std::int32_t(r.below(1000));
		const std::size_t m = posit_batch::nonzeros(x.data() + before, n, place.data(), base, found.data(), places.data());
		std::size_t k = 0;
		for (std::size_t i = 0; i < n; ++i) {
			if (x[before + i].iszero()) continue;
			if (k >= m || found[k].encoding() != x[before + i].encoding() || places[k] != base + place[i]) { fail("nonzeros", n, i); break; }
			++k;
		}
		if (k != m) fail("number of nonzeros", n, m);
		if (posit_batch::count_nonzeros(x.data() + before, n) != k) fail("count_nonzeros", n, k);
	}

	const std::size_t channels = 1 + r.below(4), lines_per_patch = 1 + r.below(r.below(3) ? 5 : 18), run = 1 + r.below(12), columns = 1 + r.below(20);
	const std::size_t height = lines_per_patch + r.below(12), width = run + r.below(20), step = 1 + r.below(2), images = 1 + r.below(4);
	const std::size_t across = (width - run) / step + 1, down = (height - lines_per_patch) / step + 1, pixels = across * down;
	const std::size_t rows = channels * lines_per_patch * run, K = images * pixels;
	const unsigned kx = r.kind(), kb = r.kind();
	std::vector<P> x(images * channels * height * width), b(columns * K);
	r.fill(x, kx);
	r.fill(b, kb);
	std::vector<double> dx(x.size() + 8, 0.0);
	posit_batch::decode(x.data(), x.size(), dx.data());

	std::vector<std::ptrdiff_t> line, a_row, a_column(K), b_row(columns), b_column(K), out_row(rows);
	std::vector<std::int32_t> corner(std::max<std::size_t>(pixels, 8));
	for (std::size_t i = 0; i < channels; ++i) for (std::size_t l = 0; l < lines_per_patch; ++l) {
		line.push_back(std::ptrdiff_t((i * height + l) * width));
		for (std::size_t v = 0; v < run; ++v) a_row.push_back(line.back() + std::ptrdiff_t(v));
	}
	for (std::size_t p = 0; p < pixels; ++p) corner[p] = std::int32_t((p / across * width + p % across) * step);
	for (std::size_t k = 0; k < K; ++k) { a_column[k] = std::ptrdiff_t(k / pixels * channels * height * width) + corner[k % pixels]; b_column[k] = std::ptrdiff_t(k); }
	for (std::size_t j = 0; j < columns; ++j) b_row[j] = std::ptrdiff_t(j * K);
	for (std::size_t i = 0; i < rows; ++i) out_row[i] = std::ptrdiff_t(i * columns);

	// image by image, some of them with all terms, on up to two objects
	Sums sums(rows, columns), other(rows, columns);
	const bool two = r.below(2) != 0;
	for (std::size_t m = 0; m < images; ++m) {
		Sums& to = two && r.below(2) ? other : sums;
		const posit_batch::extent range_x = posit_batch::extent_of(x.data() + m * channels * height * width, channels * height * width);
		if (r.below(4) == 0) {
			to.add({ dx.data(), a_row.data(), a_column.data() + m * pixels }, range_x, { b.data(), b_row.data(), b_column.data() + m * pixels }, posit_batch::extent_of(b.data(), b.size()), pixels);
			continue;
		}
		for (std::size_t j = 0; j < columns; ++j) {
			std::vector<P> values(pixels + 8);
			std::vector<std::int32_t> places(pixels + 8);
			std::vector<double> numbers(pixels + 8);
			const std::size_t n = posit_batch::nonzeros(b.data() + j * K + m * pixels, pixels, corner.data(), std::int32_t(m * channels * height * width), values.data(), places.data());
			posit_batch::decode(values.data(), n, numbers.data());
			to.add(j, dx.data(), range_x, places.data(), line.data(), run, numbers.data(), posit_batch::extent_of(values.data(), n), n);
		}
	}
	if (two) sums.merge(other);
	auto exactly = [&](std::size_t i, std::size_t j) {
		quire<P> q;
		q = P(0);
		for (std::size_t k = 0; k < K; ++k) q += quire_mul(x[std::size_t(a_row[i] + a_column[k])], b[j * K + k]);
		return quire_resolve(q);
	};
	std::vector<P> out(rows * columns);
	sums.round({ out.data(), out_row.data(), 1 }, exactly, &count);
	for (std::size_t i = 0; i < rows; ++i) for (std::size_t j = 0; j < columns; ++j) if (out[i * columns + j].encoding() != exactly(i, j).encoding() && g_failures++ < 20)
		std::printf("FAIL posit<%u,%u> patches: images %zu channels %zu lines %zu run %zu columns %zu terms %zu kinds %u %u: (%zu,%zu)\n", nbits, es, images, channels, lines_per_patch, run, columns, K, kx, kb, i, j);
}

// the kernel for patches against the same operations one by one
template<typename L>
static void patches(std::mt19937_64& g) {
	using Real = typename L::Real;
	std::normal_distribution<double> normal;
	for (std::size_t vectors = 1; vectors <= posit_batch::patch_vectors; ++vectors) for (std::size_t lines = 1; lines <= posit_batch::patch_lines(vectors); ++lines) {
		const std::size_t K = g() % 40, n = vectors * L::W;
		std::vector<Real> a(K + 1), x(5000), s(lines * n + 8 * lines), want;
		for (auto& e : a) e = Real(normal(g));
		for (auto& e : x) e = Real(normal(g));
		for (auto& e : s) e = Real(normal(g));
		std::vector<std::int32_t> place(K + 1);
		std::vector<std::ptrdiff_t> line(lines), to(lines);
		for (auto& e : place) e = std::int32_t(g() % 2000);
		for (std::size_t l = 0; l < lines; ++l) { line[l] = std::ptrdiff_t(g() % 2900); to[l] = std::ptrdiff_t(l * (n + 8)); }
		want = s;
		for (std::size_t l = 0; l < lines; ++l) for (std::size_t v = 0; v < n; ++v) {
			Real sum = 0;
			for (std::size_t k = 0; k < K; ++k) sum = std::fma(a[k], x[std::size_t(place[k] + line[l]) + v], sum);
			want[std::size_t(to[l]) + v] += sum;
		}
		posit_batch::patch_kernel_for<L>(lines, vectors)(K, a.data(), place.data(), x.data(), line.data(), s.data(), to.data());
		if (s != want && g_failures++ < 20) std::printf("FAIL patch_kernel: %zu lines, %zu vectors, %zu terms\n", lines, vectors, K);
	}
}

template<unsigned nbits, unsigned es, typename Real, typename bt = std::uint8_t>
static void check(double seconds) {
	std::atomic<u64> seed{0}, entries{0}, compensated{0};
	const auto t0 = std::chrono::steady_clock::now();
	auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
	std::vector<std::thread> pool;
	for (unsigned t = 0; t < g_threads; ++t) pool.emplace_back([&] {
		posit_batch::statistics count;
		while (elapsed() < seconds && g_failures < 50) {
			Random<nbits, es, bt> r(seed++);
			one<nbits, es, bt, Real>(r, count);
			decisions<nbits, es, bt, Real>(r);
			if constexpr (std::is_same_v<Real, double>) sums<nbits, es, bt>(r);
			if constexpr (std::is_same_v<Real, double>) sparse<nbits, es, bt>(r, count);
		}
		entries += count.entries; compensated += count.compensated;
	});
	for (auto& t : pool) t.join();
	std::printf("posit<%2u,%u,%zu> %-6s %6llu products, %9llu entries, %5.2f %% past stage 1, %llu failures\n", nbits, es, 8 * sizeof(bt), sizeof(Real) == 4 ? "float" : "double",
		(unsigned long long)seed.load(), (unsigned long long)entries.load(), 100.0 * double(compensated) / double(entries), (unsigned long long)g_failures.load());
	std::fflush(stdout);
}

int main(int argc, char** argv) {
	double seconds = 1; std::string only;
	for (int i = 1; i < argc; ++i) {
		const std::string s = argv[i];
		if (s.rfind("threads=", 0) == 0) g_threads = unsigned(std::stoul(s.substr(8)));
		else if (s == "8" || s == "16" || s == "32") only = s;
		else seconds = std::stod(s);
	}
	if (!posit_batch::available()) { std::printf("this machine has no AVX2\n"); return 0; }
	std::mt19937_64 g(1);
	for (int i = 0; i < 200; ++i) { patches<posit_batch::lanes_of<double>>(g); patches<posit_batch::lanes_of<float>>(g); }
	// compiled with -DSIZE=8, 16 or 32 the program knows only that size: much faster to build
#if !defined(SIZE) || SIZE == 8
	if (only.empty() || only == "8") {
		check<8, 0, float>(seconds); check<8, 1, float>(seconds); check<8, 2, float>(seconds);
		check<8, 0, double>(seconds); check<8, 1, double>(seconds); check<8, 2, double>(seconds); check<8, 3, double>(seconds);
	}
#endif
#if !defined(SIZE) || SIZE == 16
	if (only.empty() || only == "16") { check<16, 0, double>(seconds); check<16, 1, double>(seconds); check<16, 2, double>(seconds); check<16, 3, double>(seconds); check<16, 1, double, std::uint16_t>(seconds); }
#endif
#if !defined(SIZE) || SIZE == 32
	if (only.empty() || only == "32") { check<32, 0, double>(seconds); check<32, 1, double>(seconds); check<32, 2, double>(seconds); check<32, 3, double>(seconds); check<32, 2, double, std::uint32_t>(seconds); }
#endif
	std::printf("%s\n", g_failures ? "FAILED" : "batch products identical");
	return g_failures ? 1 : 0;
}
