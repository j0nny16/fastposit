// unpacked.cpp: does unpacked<posit> return the results of posit? Every result is compared as a double, so a value that
// is not a posit is an error, even if it would be rounded to the right one.
//   usage: unpacked small | pairs 16,1 | samples [scale=1] | functions, each with [threads=6]
//   Compiled with -DONLY=32,2 it knows one configuration, for "samples" and "small": much faster to build.
// small: sizes up to 10 bits, every pair and, up to 8 bits, every triple for fma, against posit_word.
// pairs: every pair of 16 bits against the operators of posit, which verify.cpp holds against upstream.
// samples: operands anywhere, around 1, next to ties and at the ends of the range, against posit_word.
// functions: the mathematical functions, conversions, limits and streams, against those of posit.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include <universal/number/posit/unpacked.hpp>
#include "operands.hpp"

using namespace sw::universal;
static unsigned g_threads = 6;
static double g_scale = 1.0;
static std::atomic<u64> g_failures{0}, g_compared{0};
static std::mutex g_print;

template<class F> static void parallel(u64 jobs, F job) {
	std::atomic<u64> next{0};
	std::vector<std::thread> pool;
	for (unsigned t = 0; t < g_threads; ++t) pool.emplace_back([&] { for (u64 k; (k = next++) < jobs && g_failures < 100;) job(k); });
	for (auto& t : pool) t.join();
}

// equal as doubles, NaN equal to NaN, and 0 only to +0
static bool same(double x, double y) { return std::bit_cast<u64>(x) == std::bit_cast<u64>(y) || (x != x && y != y); }

template<unsigned nbits, unsigned es>
static void fail(const char* op, u32 a, u32 b, u32 c, double got, double want) {
	if (g_failures++ >= 20) return;
	std::lock_guard<std::mutex> lock(g_print);
	std::printf("FAIL posit<%u,%u> %s a=%x b=%x c=%x: unpacked %.17g posit %.17g\n", nbits, es, op, a, b, c, got, want);
}

template<unsigned nbits, unsigned es> struct Check {
	using P = posit<nbits, es>;
	using U = unpacked<P>;
	static constexpr u32 M = u32(pw::mask<nbits>);
	static P posit_of(u32 c) { P p; p.setbits(c); return p; }
	static U make(u32 c) { return U(posit_of(c)); }
	// the reference: posit_word, the value computed bit by bit
	static double value(u64 c) { return (u32(c) == u32(pw::nar<nbits>)) ? std::numeric_limits<double>::quiet_NaN() : value_of(c, nbits, es); }
	static void is(const char* op, u32 a, u32 b, u32 c, const U& got, u64 want) {
		const double g = double(got), w = value(want);
		if (!same(g, w)) [[unlikely]] fail<nbits, es>(op, a, b, c, g, w);
		if (u32(got.pack().encoding()) != u32(want)) [[unlikely]] fail<nbits, es>("pack", u32(want), 0, 0, double(got.pack()), w);
	}
	static void is(const char* op, u32 a, u32 b, bool got, bool want) { if (got != want) [[unlikely]] fail<nbits, es>(op, a, b, 0, got, want); }

	static void binary(u32 a, u32 b) {
		const U x = make(a), y = make(b);
		is("add", a, b, 0, x + y, pw::add<nbits, es>(a, b));
		is("sub", a, b, 0, x - y, pw::sub<nbits, es>(a, b));
		is("mul", a, b, 0, x * y, pw::mul<nbits, es>(a, b));
		is("div", a, b, 0, x / y, quotient(a, b));
	}
	static u64 quotient(u32 a, u32 b) {
		if (b == 0u || a == u32(pw::nar<nbits>) || b == u32(pw::nar<nbits>)) return pw::nar<nbits>;
		return (a == 0u) ? 0u : pw::div<nbits, es>(a, b);
	}
	static void compare(u32 a, u32 b) {
		const U x = make(a), y = make(b);
		const i64 s = i64(a) - ((a & u32(pw::signbit<nbits>)) ? i64(M) + 1 : 0), t = i64(b) - ((b & u32(pw::signbit<nbits>)) ? i64(M) + 1 : 0);
		is("==", a, b, x == y, s == t); is("!=", a, b, x != y, s != t); is("<", a, b, x < y, s < t);
		is(">", a, b, x > y, s > t); is("<=", a, b, x <= y, s <= t); is(">=", a, b, x >= y, s >= t);
	}
	static void unary(u32 a) {
		const U x = make(a);
		const u32 negative = u32(0u - a) & M;
		const bool below = (a & u32(pw::signbit<nbits>)) != 0u, nar = a == u32(pw::nar<nbits>);
		is("value", a, 0, 0, x, a);
		is("neg", a, 0, 0, U(0) - x, negative);
		is("neg", a, 0, 0, -x + U(0), negative);
		is("-", a, 0, 0, -x, negative);
		is("neg neg", a, 0, 0, -(-x), a);
		is("abs", a, 0, 0, abs(x), (below && !nar) ? negative : a);
		is("sqrt", a, 0, 0, sqrt(x), pw::sqrt<nbits, es>(a));
		is("sqrt of -", a, 0, 0, sqrt(-x), pw::sqrt<nbits, es>(negative));
		is("isnar", a, 0, x.isnar(), nar); is("iszero", a, 0, x.iszero() && (-x).iszero(), a == 0u); is("isneg", a, 0, x.isneg(), below);
		U up = x, down = x;
		++up; --down;
		is("++", a, 0, 0, up, (a + 1u) & M); is("--", a, 0, 0, down, (a - 1u) & M);
	}
	static void quaternary(u32 a, u32 b, u32 c, u32 d) {
		is("fmma", a, b, c, fmma(make(a), make(b), make(c), make(d)), pw::fmma<nbits, es>(a, b, c, d));
		is("fmma minus", a, b, c, fmma(make(a), make(b), make(c), make(d), false), pw::fmma<nbits, es>(a, b, c, pw::negate<nbits>(d)));
	}
	static void ternary(u32 a, u32 b, u32 c) { is("fma", a, b, c, fma(make(a), make(b), make(c)), pw::fma<nbits, es>(a, b, c)); }

	static void small() {
		const u64 count = u64(M) + 1;
		parallel(count, [&](u64 a) {
			unary(u32(a));
			for (u64 b = 0; b < count; ++b) {
				binary(u32(a), u32(b)); compare(u32(a), u32(b));
				if constexpr (nbits <= 8u) for (u64 c = 0; c < count; ++c) ternary(u32(a), u32(b), u32(c));
			}
		});
		g_compared += count * count * 10 + count * 12 + (nbits <= 8u ? count * count * count : 0);
	}
	static void pairs() {
		const u64 count = u64(M) + 1;
		std::vector<P> p(count);
		std::vector<U> u(count);
		for (u64 b = 0; b < count; ++b) { p[b] = posit_of(u32(b)); u[b] = U(p[b]); }
		for (u64 a = 0; a < count; ++a) unary(u32(a));
		parallel(count, [&](u64 a) {
			const P x = p[a];
			const U y = u[a];
			const auto all = [&](const char* op, auto f) {
				u64 wrong = 0;
				for (u64 b = 0; b < count; ++b) wrong += !same(double(f(y, u[b])), double(f(x, p[b])));
				if (wrong != 0) for (u64 b = 0; b < count; ++b) if (!same(double(f(y, u[b])), double(f(x, p[b])))) fail<nbits, es>(op, u32(a), u32(b), 0, double(f(y, u[b])), double(f(x, p[b])));
			};
			all("add", [](const auto& r, const auto& s) { return r + s; });
			all("sub", [](const auto& r, const auto& s) { return r - s; });
			all("mul", [](const auto& r, const auto& s) { return r * s; });
			all("div", [](const auto& r, const auto& s) { return r / s; });
			u64 wrong = 0;
			for (u64 b = 0; b < count; ++b) wrong += ((y < u[b]) != (x < p[b])) + ((y == u[b]) != (x == p[b])) + ((y <= u[b]) != (x <= p[b]));
			if (wrong != 0) for (u64 b = 0; b < count; ++b) compare(u32(a), u32(b));
		});
		g_compared += count * count * 7;
	}
	static void samples(u64 per_kind) {
		const u64 chunk = 1u << 14, jobs = per_kind / chunk + 1;
		for (int kind = 0; kind < KINDS; ++kind) parallel(jobs, [&](u64 job) {
			Rng r(job * 1000003u + nbits * 131u + es * 7u + unsigned(kind) * 100003u + 77u);
			double x;
			u32 a, b, c, d;
			using G = Gen<nbits, es>;
			const Kind k = Kind(kind);
			for (u64 i = 0; i < chunk; ++i) {
				G::operands(k, ADD, r, a, b, c, d, x); is("add", a, b, 0, make(a) + make(b), pw::add<nbits, es>(a, b));
				G::operands(k, SUB, r, a, b, c, d, x); is("sub", a, b, 0, make(a) - make(b), pw::sub<nbits, es>(a, b)); compare(a, b);
				G::operands(k, MUL, r, a, b, c, d, x); is("mul", a, b, 0, make(a) * make(b), pw::mul<nbits, es>(a, b));
				G::operands(k, DIV, r, a, b, c, d, x); is("div", a, b, 0, make(a) / make(b), quotient(a, b));
				G::operands(k, SQRT, r, a, b, c, d, x); unary(a);
				G::operands(k, FMA, r, a, b, c, d, x); ternary(a, b, c);
				G::operands(k, FMMA, r, a, b, c, d, x); quaternary(a, b, c, d);
				G::operands(k, FROM_DOUBLE, r, a, b, c, d, x); is("from double", 0, 0, 0, U(x), ref_from_double<nbits, es>(x));
			}
		});
		g_compared += KINDS * jobs * chunk * 24;
	}
	// everything that goes through the posit
	static void functions(u64 step) {
		const u64 count = u64(M) + 1;
		parallel(256, [&](u64 job) {
			for (u64 a = job * count / 256; a < (job + 1) * count / 256; a += step) {
				const P p = posit_of(u32(a)), q = posit_of(u32(a * 40503u + 12345u) & M);
				const U x(p), y(q);
				#define SAME(f) if (!same(double(f(x)), double(f(p)))) fail<nbits, es>(#f, u32(a), 0, 0, double(f(x)), double(f(p)));
				SAME(exp) SAME(exp2) SAME(exp10) SAME(expm1) SAME(log) SAME(log2) SAME(log10) SAME(log1p) SAME(sin) SAME(cos) SAME(tan) SAME(asin) SAME(acos) SAME(atan)
				SAME(sinh) SAME(cosh) SAME(tanh) SAME(asinh) SAME(acosh) SAME(atanh) SAME(floor) SAME(ceil) SAME(trunc) SAME(round) SAME(fabs)
				#undef SAME
				#define SAME(f) if (!same(double(f(x, y)), double(f(p, q)))) fail<nbits, es>(#f, u32(a), u32(q.encoding()), 0, double(f(x, y)), double(f(p, q)));
				SAME(pow) SAME(atan2) SAME(hypot) SAME(fmod) SAME(min) SAME(max) SAME(copysign)
				#undef SAME
				if (!same(double(fmma(x, y, y, x, false)), double(fmma(p, q, q, p, false)))) fail<nbits, es>("fmma", u32(a), 0, 0, 0, 0);
				if (!p.isnar()) is("to float and int", u32(a), 0, float(x) == float(p) && int(trunc(p / P(1000))) == int(trunc(x / U(1000))), true);
				if (isnan(x) != isnan(p) || isfinite(x) != isfinite(p) || x.scale() != p.scale()) fail<nbits, es>("classification", u32(a), 0, 0, 0, 0);
			}
		});
		g_compared += count / step * 36;
		std::ostringstream s, t;
		s << std::setprecision(9) << U(1.0 / 3) << ' ' << std::setw(12) << U(-3) << U(SpecificValue::nar);
		t << std::setprecision(9) << P(1.0 / 3) << ' ' << std::setw(12) << P(-3) << P(SpecificValue::nar);
		U read; std::istringstream("0.3125") >> read;
		using L = std::numeric_limits<U>; using K = std::numeric_limits<P>;
		const bool good = s.str() == t.str() && P(read) == P(0.3125) && L::digits == K::digits && P(L::max()) == K::max() && P(L::min()) == K::min() && P(L::lowest()) == K::lowest()
			&& P(L::epsilon()) == K::epsilon() && L::quiet_NaN().isnar() && L::is_specialized;
		if (!good) fail<nbits, es>("streams or limits", 0, 0, 0, 0, 0);
		// with posits and native numbers, on either side
		const P p(1.5);
		U u = p;
		u += p; u *= 2; u -= 0.5f; u /= U(p);                       // ((1.5 + 1.5) * 2 - 0.5) / 1.5
		const P mixed = p * u + 1 - 2.0 * u / p, want = p * (P(5.5) / p) + P(1) - P(2) * (P(5.5) / p) / p;
		if (!(mixed == want) || !(u > 1) || !(p < u) || !(2 != u)) fail<nbits, es>("mixed operands", 0, 0, 0, double(mixed), double(want));
	}
};

int main(int argc, char** argv) {
	const std::string part = argc > 1 ? argv[1] : "", config = argc > 2 ? argv[2] : "";
	for (int i = 2; i < argc; ++i) {
		const std::string s = argv[i];
		if (s.rfind("threads=", 0) == 0) g_threads = unsigned(std::stoul(s.substr(8)));
		else if (s.rfind("scale=", 0) == 0) g_scale = std::stod(s.substr(6));
	}
	const auto t0 = std::chrono::steady_clock::now();
	const u64 n = u64(g_scale * 4e6);
#if defined(ONLY)
	if (part == "small") { if constexpr (Check<ONLY>::P::nbits <= 10) Check<ONLY>::small(); }
	else if (part == "samples") Check<ONLY>::samples(n);
#else
	if (part == "small") {
		Check<3, 0>::small(); Check<4, 1>::small(); Check<5, 0>::small(); Check<5, 2>::small(); Check<6, 3>::small(); Check<7, 1>::small();
		Check<8, 0>::small(); Check<8, 1>::small(); Check<8, 2>::small(); Check<8, 3>::small(); Check<9, 0>::small(); Check<9, 1>::small(); Check<10, 2>::small(); Check<10, 1>::small();
	}
	else if (part == "pairs" && config == "16,1") Check<16, 1>::pairs();
	else if (part == "pairs" && config == "16,2") Check<16, 2>::pairs();
	else if (part == "samples") {
		Check<32, 2>::samples(5 * n); Check<16, 1>::samples(n); Check<16, 2>::samples(n);
		Check<12, 1>::samples(n); Check<16, 0>::samples(n); Check<16, 4>::samples(n); Check<20, 1>::samples(n); Check<24, 2>::samples(n); Check<27, 0>::samples(n);
		Check<28, 0>::samples(n); Check<28, 1>::samples(n); Check<29, 2>::samples(n); Check<30, 2>::samples(n); Check<31, 1>::samples(n);
		Check<32, 0>::samples(n); Check<32, 1>::samples(n); Check<32, 3>::samples(n); Check<32, 4>::samples(n);
	}
	else if (part == "functions") {
		Check<8, 0>::functions(1); Check<8, 2>::functions(1); Check<16, 1>::functions(1); Check<16, 2>::functions(1); Check<32, 2>::functions(100003); Check<12, 1>::functions(1);
	}
#endif
	else { std::printf("usage: unpacked small | pairs 16,1 | pairs 16,2 | samples [scale=1] | functions, each with [threads=6]\n"); return 2; }
	std::printf("unpacked %s %s: %s, %.3g comparisons, %llu failures, %.1f s\n", part.c_str(), config.c_str(), g_failures == 0 ? "identical" : "DIFFERENT", double(g_compared), (unsigned long long)g_failures, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
	return g_failures == 0 ? 0 : 1;
}
