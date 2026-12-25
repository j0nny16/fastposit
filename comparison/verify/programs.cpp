// programs.cpp: chains of operations. Random formulas of 1 to 12 steps run on single posits, on whole arrays through
// posit_batch::transform, and on unpacked posits, and all have to give the same bits.
//   usage: programs [programs per format = 4000] [seed=1] [threads=6] [8|16|32]
// A step takes any of four numbers, or a constant in place of one of them, and overwrites one of the four. So values far
// outside the usual, NaR, zeros of either sign and numbers that cancel turn up on their own. In a third of the programs
// the first step has operands whose result lies next to a tie, and in a quarter NaR and zeros are strewn into the arrays.
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <vector>
#include <universal/number/posit/posit.hpp>
#include <universal/number/posit/unpacked.hpp>
#include <universal/number/posit/batch.hpp>
#include "near_tie.hpp"

using namespace sw::universal;
using u64 = std::uint64_t;
static unsigned g_threads = 6;
static u64 g_programs = 4000, g_seed = 1;
static std::atomic<u64> g_failures{0}, g_compared{0}, g_nar{0};
static std::mutex g_print;

enum Op { add, sub, mul, div_, sqrt_, abs_, min_, max_, neg, fma_, fmma_, add_to, sub_from, mul_by, div_by, ARITHMETIC,
          exp_ = ARITHMETIC, log_, sin_, tanh_, atan_, pow_, floor_, ALL };
static const char* const op_name[ALL] = { "+", "-", "*", "/", "sqrt", "abs", "min", "max", "neg", "fma", "fmma", "+=", "-=", "*=", "/=", "exp", "log", "sin", "tanh", "atan", "pow", "floor" };

struct Step { unsigned op, to, a, b, c, d, constant; };      // constant: 0 none, 1 in place of a, 2 of b
template<typename P> struct Program { std::vector<Step> steps; std::vector<P> k; };

// Real: a posit, a strip of an array, or an unpacked posit. K: the type of the constants
template<bool functions, typename K, typename P, typename Real>
[[gnu::always_inline]] inline void execute(const Program<P>& program, Real (&r)[4]) {
	for (std::size_t s = 0; s < program.steps.size(); ++s) {
		const Step& t = program.steps[s];
		const K k(program.k[s]);
		const Real a = r[t.a], b = r[t.b], c = r[t.c], d = r[t.d];
		Real& y = r[t.to];
		const auto two = [&](auto f) { if (t.constant == 1) y = f(k, b); else if (t.constant == 2) y = f(a, k); else y = f(a, b); };
		switch (t.op) {
		case add: two([](const auto& x, const auto& z) { return Real(x + z); }); break;
		case sub: two([](const auto& x, const auto& z) { return Real(x - z); }); break;
		case mul: two([](const auto& x, const auto& z) { return Real(x * z); }); break;
		case div_: two([](const auto& x, const auto& z) { return Real(x / z); }); break;
		case min_: two([](const auto& x, const auto& z) { return Real(min(x, z)); }); break;
		case max_: two([](const auto& x, const auto& z) { return Real(max(x, z)); }); break;
		case sqrt_: y = sqrt(a); break;
		case abs_: y = abs(a); break;
		case neg: y = -a; break;
		case fma_: if (t.constant == 1) y = fma(a, k, c); else if (t.constant == 2) y = fma(a, b, k); else y = fma(a, b, c); break;
		case fmma_: if (t.constant == 1) y = fmma(k, b, c, d); else if (t.constant == 2) y = fmma(a, b, c, k); else y = fmma(a, b, c, d); break;
		case add_to: if (t.constant) y += k; else y += a; break;
		case sub_from: if (t.constant) y -= k; else y -= a; break;
		case mul_by: if (t.constant) y *= k; else y *= a; break;
		case div_by: if (t.constant) y /= k; else y /= a; break;
		default:
			if constexpr (functions) switch (t.op) {
			case exp_: y = exp(a); break;
			case log_: y = log(a); break;
			case sin_: y = sin(a); break;
			case tanh_: y = tanh(a); break;
			case atan_: y = atan(a); break;
			case pow_: y = pow(a, b); break;
			case floor_: y = floor(a); break;
			default: break;
			}
		}
	}
}

template<typename P> struct Values {
	std::mt19937_64 g;
	explicit Values(u64 seed) : g(seed) {}
	u64 below(u64 n) { return g() % n; }
	double normal() { return std::normal_distribution<double>()(g); }
	// 0, 1: normal, 2: any encoding, NaR included, 3: small multiples of a power of two, 4: close to the ends of the range
	P value(unsigned kind) {
		P p;
		switch (kind) {
		case 0: case 1: return P(normal());
		case 2: if (below(40) == 0) p.setnar(); else p.setbits(g()); return p;
		case 3: return P(std::ldexp(double(int(below(17)) - 8), -int(below(4))));
		default: p.setbits(below(2) ? 1 + below(12) : (u64(1) << (P::nbits - 1)) - 1 - below(12)); return below(2) ? -p : p;
		}
	}
	// operands of a first step whose result lies next to a tie, and one of the operations for which it does
	unsigned near_tie_operands(unsigned kind, P (&v)[4]) {
		const auto sign = [&](const P& p) { return below(2) ? p : -p; };
		const P tiny = below(4) == 0 ? P(0) : P(normal() * std::exp2(-double(30 + below(80))));
		v[0] = P(normal()); v[1] = P(normal()); v[2] = tiny; v[3] = P(normal());
		switch (kind) {
		case 0: { const auto pair = near_tie_product<P>(g); v[0] = sign(pair.first); v[1] = sign(pair.second); return below(3) == 0 ? unsigned(mul) : below(2) ? unsigned(fma_) : unsigned(fmma_); }
		case 1: v[1] = P(1.0 + 0.125 * double(1 + below(7))); return below(2) ? unsigned(fma_) : unsigned(fmma_);      // the product is often a tie
		case 2: {
			P next = v[0]; ++next;
			v[1] = sign(P((double(next) - double(v[0])) * 0.5 * (1.0 + (below(2) ? 1.0 : -1.0) * std::exp2(-double(10 + below(20))))));
			return below(2) ? unsigned(add) : unsigned(sub);
		}
		case 3: { const auto pair = near_tie_quotient<P>(g); v[0] = sign(pair.first); v[1] = sign(pair.second); return div_; }
		default: v[0] = near_tie_root<P>(g); return sqrt_;
		}
	}
	Program<P> program(unsigned ops) {
		Program<P> p;
		for (u64 n = 1 + below(12); n > 0; --n) {
			Step t;
			t.op = unsigned(below(ops));
			t.to = unsigned(below(4)); t.a = unsigned(below(4)); t.b = unsigned(below(4)); t.c = unsigned(below(4)); t.d = unsigned(below(4));
			t.constant = unsigned(below(4));
			p.steps.push_back(t);
			p.k.push_back(value(unsigned(below(5))));
		}
		return p;
	}
};

template<typename P>
static void fail(const char* what, const Program<P>& program, std::size_t i, unsigned result, const P& got, const P& want) {
	if (g_failures++ >= 10) return;
	std::lock_guard<std::mutex> lock(g_print);
	std::printf("FAIL posit<%u,%u> %s: element %zu, result %u: %llx instead of %llx after", P::nbits, P::es, what, i, result, (unsigned long long)got.encoding(), (unsigned long long)want.encoding());
	for (const Step& t : program.steps) std::printf(" [%u: %s %u %u %u %u, constant %u]", t.to, op_name[t.op], t.a, t.b, t.c, t.d, t.constant);
	std::printf("\n");
}

template<unsigned nbits, unsigned es, typename bt = std::uint8_t>
static void check() {
	using P = posit<nbits, es, bt>;
	using U = unpacked<P>;
	const auto t0 = std::chrono::steady_clock::now();
	const u64 failed = g_failures, compared = g_compared;
	std::atomic<u64> next{0};
	std::vector<std::thread> pool;
	for (unsigned t = 0; t < g_threads; ++t) pool.emplace_back([&] {
		for (u64 j; (j = next++) < g_programs && g_failures < 100;) {
			Values<P> r(g_seed * 1000003 + j);
			const std::size_t n = r.below(5) == 0 ? r.below(70) : 200 + r.below(900);
			std::vector<P> x[4], want[4], got[4];
			for (auto& v : x) { v.resize(n); const unsigned kind = unsigned(r.below(5)); for (P& p : v) p = r.value(kind); }
			const bool functions = j % 4 == 3;                    // which transform does not have
			Program<P> program = r.program(functions ? unsigned(ALL) : unsigned(ARITHMETIC));
			if (r.below(3) == 0) {
				const unsigned kind = unsigned(r.below(5));
				P v[4];
				for (std::size_t i = 0; i < n; ++i) { r.near_tie_operands(kind, v); for (unsigned k = 0; k < 4; ++k) x[k][i] = v[k]; }
				program.steps[0] = Step{ r.near_tie_operands(kind, v), program.steps[0].to, 0, 1, 2, 3, 0 };
			}
			if (r.below(4) == 0) for (auto& v : x) for (P& p : v) { const u64 special = r.below(60); if (special == 0) p.setnar(); else if (special < 4) p.setzero(); }
			for (auto& v : want) v.resize(n);
			u64 nar = 0;
			for (std::size_t i = 0; i < n; ++i) {
				P v[4] = { x[0][i], x[1][i], x[2][i], x[3][i] };
				if (functions) execute<true, P>(program, v); else execute<false, P>(program, v);
				for (unsigned k = 0; k < 4; ++k) { want[k][i] = v[k]; nar += v[k].isnar(); }
				U u[4] = { U(x[0][i]), U(x[1][i]), U(x[2][i]), U(x[3][i]) };
				if (functions) execute<true, U>(program, u); else execute<false, U>(program, u);
				for (unsigned k = 0; k < 4; ++k) {
					const P p = u[k].pack();
					if (p.encoding() != v[k].encoding()) fail("unpacked", program, i, k, p, v[k]);
					// the value itself has to be that of the posit, not only round to it
					else if (!p.isnar() && double(u[k]) != double(v[k])) fail("value of unpacked", program, i, k, p, v[k]);
				}
			}
			g_compared += 4 * n; g_nar += nar;
			if (functions) continue;
			const bool in_place = r.below(3) == 0;
			for (unsigned k = 0; k < 4; ++k) { if (in_place) got[k] = x[k]; else got[k].assign(n + 1, P(7)); }
			const P* const from[4] = { in_place ? got[0].data() : x[0].data(), in_place ? got[1].data() : x[1].data(), in_place ? got[2].data() : x[2].data(), in_place ? got[3].data() : x[3].data() };
			posit_batch::transform(n, [&program](const auto& a, const auto& b, const auto& c, const auto& d) {
				using Real = std::decay_t<decltype(a)>;
				Real v[4] = { a, b, c, d };
				execute<false, P>(program, v);
				return std::tuple(v[0], v[1], v[2], v[3]);
			}, std::tuple(got[0].data(), got[1].data(), got[2].data(), got[3].data()), from[0], from[1], from[2], from[3]);
			for (unsigned k = 0; k < 4; ++k) {
				for (std::size_t i = 0; i < n; ++i) if (got[k][i].encoding() != want[k][i].encoding()) fail("transform", program, i, k, got[k][i], want[k][i]);
				if (!in_place && got[k][n].encoding() != P(7).encoding()) fail("transform, behind the end", program, n, k, got[k][n], P(7));
			}
			g_compared += 4 * n;
		}
	});
	for (auto& t : pool) t.join();
	std::printf("posit<%2u,%u,%2zu> %.2e results, %4.1f %% NaR, %llu failures, %.1f s\n", nbits, es, 8 * sizeof(bt), double(g_compared - compared), 100.0 * double(g_nar.exchange(0)) / double(g_compared - compared) * 2,
		(unsigned long long)(g_failures - failed), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
	std::fflush(stdout);
}

int main(int argc, char** argv) {
	std::string only;
	for (int i = 1; i < argc; ++i) {
		const std::string s = argv[i];
		if (s.rfind("threads=", 0) == 0) g_threads = unsigned(std::stoul(s.substr(8)));
		else if (s.rfind("seed=", 0) == 0) g_seed = std::stoull(s.substr(5));
		else if (s == "8" || s == "16" || s == "32") only = s;
		else g_programs = std::strtoull(argv[i], nullptr, 10);
	}
	// compiled with -DSIZE=8, 16 or 32 the program knows only that size
#if !defined(SIZE) || SIZE == 8
	if (only.empty() || only == "8") { check<8, 0>(); check<8, 1>(); check<8, 2>(); check<8, 3>(); check<10, 1>(); }
#endif
#if !defined(SIZE) || SIZE == 16
	if (only.empty() || only == "16") { check<16, 0>(); check<16, 1>(); check<16, 2>(); check<16, 3>(); check<16, 2, std::uint16_t>(); check<13, 2>(); }
#endif
#if !defined(SIZE) || SIZE == 32
	if (only.empty() || only == "32") { check<32, 0>(); check<32, 1>(); check<32, 2>(); check<32, 3>(); check<32, 2, std::uint32_t>(); check<24, 1>(); }
#endif
	std::printf("%s\n", g_failures ? "FAILED" : "chains of operations identical");
	return g_failures ? 1 : 0;
}
