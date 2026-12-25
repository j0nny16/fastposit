// elementwise.cpp: the array operations of number/posit/batch.hpp against the scalar operators, which
// verify.cpp holds against upstream, and dot and matmul against the quire.
//   usage: elementwise [8|16|32|float|dot] [scale=1] [every=1] [threads=20]      every=100: one block in 100, for sanitizers
// 8 bits: every pair, and every triple for fma. 16 bits: every pair with scale=16, else every 16th block.
// 32 bits: random operands, a third of them chosen so that sums cancel almost completely.
#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include <universal/number/posit/batch.hpp>
#include "near_tie.hpp"

using namespace sw::universal;
namespace batch = sw::universal::posit_batch;
using u64 = std::uint64_t;
static unsigned g_threads = 20;
static u64 g_scale = 1, g_every = 1;
static std::atomic<u64> g_failures{0}, g_compared{0};
static constexpr std::size_t N = 4096;

template<class F> static void parallel(u64 jobs, F job) {
	std::atomic<u64> next{0};
	std::vector<std::thread> pool;
	for (unsigned t = 0; t < g_threads; ++t) pool.emplace_back([&] { for (u64 k; (k = g_every * next++) < jobs && g_failures < 100;) job(k); });
	for (auto& t : pool) t.join();
}
template<class P> static P from(u64 u) { P p; p.setbits(u); return p; }
template<class T> static u64 raw(const T& x) {
	if constexpr (std::is_floating_point_v<T>) { if (std::isnan(x)) return ~u64(0); u64 u = 0; std::memcpy(&u, &x, sizeof x); return u; }
	else return x.encoding();
}
template<class R> static void same(const char* type, const char* op, std::size_t n, const R* got, const R* want, const char* inputs = "") {
	g_compared += n;
	for (std::size_t i = 0; i < n; ++i) if (raw(got[i]) != raw(want[i]) && g_failures++ < 20)
		std::printf("FAIL %s %s %s element %zu: batch %llx scalar %llx\n", type, op, inputs, i, (unsigned long long)raw(got[i]), (unsigned long long)raw(want[i]));
}

template<unsigned nbits, unsigned es, typename bt> struct Check {
	using P = posit<nbits, es, bt>;
	static inline std::string name = "posit<" + std::to_string(nbits) + "," + std::to_string(es) + ">";
	struct Block { P a[N], b[N], c[N], d[N], r[N], w[N]; };

	static void binary(Block& k, std::size_t n) {
		#define COMPARE(op, scalar) batch::op(n, k.a, k.b, k.r); for (std::size_t i = 0; i < n; ++i) k.w[i] = scalar; same(name.c_str(), #op, n, k.r, k.w);
		COMPARE(add, k.a[i] + k.b[i]) COMPARE(sub, k.a[i] - k.b[i]) COMPARE(mul, k.a[i] * k.b[i]) COMPARE(div, k.a[i] / k.b[i])
		#undef COMPARE
	}
	// one value for all elements, in place, and lengths that are no multiple of eight
	static void variants(Block& k, std::mt19937_64& g) {
		const std::size_t n = g() % 70, at = g() % 50;
		const P s = k.b[g() % N], t = k.c[g() % N];
		#define COMPARE(op, scalar) std::memcpy(static_cast<void*>(k.r), k.a, sizeof k.r); std::memcpy(static_cast<void*>(k.w), k.a, sizeof k.w); \
			batch::op(n, k.r + at, s, k.r + at); for (std::size_t i = at; i < at + n; ++i) k.w[i] = scalar; same(name.c_str(), #op " in place by one value", 200, k.r, k.w);
		COMPARE(add, k.a[i] + s) COMPARE(sub, k.a[i] - s) COMPARE(mul, k.a[i] * s) COMPARE(div, k.a[i] / s)
		#undef COMPARE
		batch::fma(n, k.a + at, s, k.c + at, k.r); for (std::size_t i = 0; i < n; ++i) k.w[i] = fma(k.a[at + i], s, k.c[at + i]); same(name.c_str(), "fma by one value", n, k.r, k.w);
		batch::fma(n, k.a + at, s, k.c[at], k.r); for (std::size_t i = 0; i < n; ++i) k.w[i] = fma(k.a[at + i], s, k.c[at]); same(name.c_str(), "fma by one value plus one value", n, k.r, k.w);
		batch::fmma(n, k.a + at, s, k.c + at, t, k.r); for (std::size_t i = 0; i < n; ++i) k.w[i] = fmma(k.a[at + i], s, k.c[at + i], t); same(name.c_str(), "fmma", n, k.r, k.w);
	}
	static void ternary(Block& k, std::size_t n) {
		batch::fma(n, k.a, k.b, k.c, k.r); for (std::size_t i = 0; i < n; ++i) k.w[i] = fma(k.a[i], k.b[i], k.c[i]); same(name.c_str(), "fma", n, k.r, k.w);
	}
	static void unary(Block& k, std::size_t n) {
		batch::sqrt(n, k.a, k.r); for (std::size_t i = 0; i < n; ++i) k.w[i] = sqrt(k.a[i]); same(name.c_str(), "sqrt", n, k.r, k.w);
	}
	template<class To> static void to(const char* what, const P* a, std::size_t n) {
		std::vector<To> r(n), w(n);
		batch::convert(n, a, r.data()); for (std::size_t i = 0; i < n; ++i) w[i] = To(a[i]); same(name.c_str(), what, n, r.data(), w.data());
	}
	static void conversions(const P* a, std::size_t n) {
		to<float>("to float", a, n); to<double>("to double", a, n);
		to<posit<8, 0>>("to posit<8,0>", a, n); to<posit<8, 2>>("to posit<8,2>", a, n);
		to<posit<16, 1>>("to posit<16,1>", a, n); to<posit<16, 2>>("to posit<16,2>", a, n); to<posit<32, 2>>("to posit<32,2>", a, n);
	}
	// operands with every exponent, or close to each other, or such that c nearly cancels a b, or whose
	// product, sum, quotient or root is close to a tie
	static void random(Block& k, std::mt19937_64& g) {
		std::normal_distribution<double> normal;
		const unsigned kind = unsigned(g() % 8);
		for (std::size_t i = 0; i < N; ++i) {
			if (kind >= 3) {
				const double tiny = normal(g) * std::exp2(-double(30 + g() % 80));
				k.a[i] = P(normal(g)); k.c[i] = P(tiny); k.d[i] = P(normal(g));
				if (kind == 3) k.b[i] = P(1.0 + 0.125 * double(1 + g() % 7));          // a b is often a tie, c moves it
				else if (kind == 4) {                                                  // a + b is close to a tie
					P next = k.a[i]; ++next;
					k.b[i] = P((double(next) - double(k.a[i])) * 0.5 * (1.0 + (g() % 2 ? 1.0 : -1.0) * std::exp2(-double(10 + g() % 20))));
				}
				else if (kind == 7) k.a[i] = near_tie_root<P>(g);
				else { const auto pair = kind == 5 ? near_tie_product<P>(g) : near_tie_quotient<P>(g); k.a[i] = pair.first; k.b[i] = g() % 2 ? pair.second : -pair.second; }
				continue;
			}
			if (kind == 0) { k.a[i] = from<P>(g()); k.b[i] = from<P>(g()); k.c[i] = from<P>(g()); k.d[i] = from<P>(g()); }
			else {
				k.a[i] = P(normal(g)); k.b[i] = P(normal(g)); k.d[i] = P(normal(g));
				if (kind == 1) k.c[i] = P(normal(g) * std::exp2(-double(g() % 60)));
				else k.c[i] = from<P>((-(k.a[i] * k.b[i])).encoding() + (g() % 5) - 2);
			}
		}
	}
	// a[i] s + b[i] t with b[i] such that the products nearly cancel
	static void cancelling(Block& k, std::mt19937_64& g) {
		const P s = k.b[0], t = k.d[0];
		if (s.isnar() || t.isnar() || t.iszero()) return;
		for (std::size_t i = 0; i < N; ++i) k.c[i] = from<P>((-(k.a[i] * s) / t).encoding() + (g() % 5) - 2);
		batch::fmma(N, k.a, s, k.c, t, k.r); for (std::size_t i = 0; i < N; ++i) k.w[i] = fmma(k.a[i], s, k.c[i], t); same(name.c_str(), "fmma cancelling", N, k.r, k.w);
	}
	static void all() {
		const auto t0 = std::chrono::steady_clock::now();
		const u64 before = g_compared;
		if constexpr (nbits <= 16) {   // pairs
			const u64 blocks = (u64(1) << (2 * nbits)) / N, step = nbits == 16 ? (g_scale >= 16 ? 1 : 16 / g_scale) : 1;
			parallel(blocks / step, [&](u64 j) {
				auto k = std::make_unique<Block>();
				const u64 block = j * step + (step > 1 ? (j * 11) % step : 0);
				for (std::size_t i = 0; i < N; ++i) { const u64 x = block * N + i; k->a[i] = from<P>(x >> nbits); k->b[i] = from<P>(x); }
				binary(*k, N);
			});
		}
		if constexpr (nbits == 8) parallel((u64(1) << 24) / N, [&](u64 j) {
			auto k = std::make_unique<Block>();
			for (std::size_t i = 0; i < N; ++i) { const u64 x = j * N + i; k->a[i] = from<P>(x >> 16); k->b[i] = from<P>(x >> 8); k->c[i] = from<P>(x); }
			ternary(*k, N);
		});
		if constexpr (nbits <= 16) parallel((1u << nbits) / 256, [&](u64 j) {
			auto k = std::make_unique<Block>();
			for (std::size_t i = 0; i < 256; ++i) k->a[i] = from<P>(j * 256 + i);
			unary(*k, 256); conversions(k->a, 256);
		});
		parallel(8000 * g_scale, [&](u64 j) {
			auto k = std::make_unique<Block>();
			std::mt19937_64 g(j);
			random(*k, g);
			binary(*k, N); ternary(*k, N); variants(*k, g); unary(*k, N); conversions(k->a, 512); cancelling(*k, g);
		});
		std::printf("%s bt %zu: %.2e results, %llu failures, %.1f s\n", name.c_str(), 8 * sizeof(bt), double(g_compared - before), (unsigned long long)g_failures.load(),
			std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
		std::fflush(stdout);
	}
	// from every 16th block of floats, and from doubles in random exponents
	static void from_native() {
		const u64 step = g_scale >= 16 ? 1 : 16 / g_scale;
		parallel((u64(1) << 32) / N / step, [&](u64 j) {
			std::vector<float> f(N); std::vector<double> d(N); std::vector<P> r(N), w(N);
			const u64 block = j * step + (j * 7) % step;
			std::mt19937_64 g(j);
			for (std::size_t i = 0; i < N; ++i) { f[i] = std::bit_cast<float>(std::uint32_t(block * N + i)); d[i] = std::bit_cast<double>((g() & 0x800fffffffffffffull) | ((u64(1023) - 130 + g() % 260) << 52)); }
			batch::convert(N, f.data(), r.data()); for (std::size_t i = 0; i < N; ++i) w[i] = P(f[i]); same(name.c_str(), "from float", N, r.data(), w.data());
			batch::convert(N, d.data(), r.data()); for (std::size_t i = 0; i < N; ++i) w[i] = P(d[i]); same(name.c_str(), "from double", N, r.data(), w.data());
		});
		std::printf("%s from float and double: %llu failures\n", name.c_str(), (unsigned long long)g_failures.load()); std::fflush(stdout);
	}
	// single dot products and matmul, with a share of NaR, zeros and values that make ties
	static void sums() {
		parallel(3000 * g_scale, [&](u64 j) {
			std::mt19937_64 g(j); std::normal_distribution<double> normal;
			auto value = [&](unsigned kind) { return kind == 0 ? from<P>(g()) : kind == 1 ? P(normal(g)) : kind == 2 ? P(double(int(g() % 9) - 4) * 0.25) : P(normal(g) * std::exp2(double(int(g() % 40) - 20))); };
			auto bar = [&](std::size_t n, auto a, auto b) { quire<P> q; for (std::size_t k = 0; k < n; ++k) q += quire_mul(a(k), b(k)); return quire_resolve(q); };
			for (unsigned round = 0; round < 20; ++round) {
				{
					std::vector<P> a, b;
					near_tie(g, 7 + g() % 40, a, b);
					P got; const P want = bar(a.size(), [&](std::size_t k) { return a[k]; }, [&](std::size_t k) { return b[k]; });
					if (batch::dot(a.size(), a.data(), 1, b.data(), 1, got)) same(name.c_str(), "dot near a tie", 1, &got, &want); else ++g_close;
				}
				const std::size_t n = g() % (g() % 4 ? 40 : 700), ia = 1 + g() % 3, ib = 1 + g() % 3;
				const unsigned ka = unsigned(g() % 4), kb = unsigned(g() % 4);
				std::vector<P> a(n * ia + 1), b(n * ib + 1);
				for (auto& x : a) x = value(ka);
				for (auto& x : b) x = value(kb);
				if (ka == 0) for (auto& x : a) if (x.isnar()) x = P(1);
				P got; const P want = bar(n, [&](std::size_t k) { return a[k * ia]; }, [&](std::size_t k) { return b[k * ib]; });
				if (batch::dot(n, a.data(), ia, b.data(), ib, got)) same(name.c_str(), "dot", 1, &got, &want);
				else ++g_undecided;
				{
					quire<P> q; for (std::size_t k = 0; k < n; ++k) q += a[k * ia];
					const P total = quire_resolve(q);
					got = batch::fused_sum(n, a.data(), ia);
					same(name.c_str(), "sum", 1, &got, &total);
				}
				{	// v, half the gap above it, something tiny and pairs that cancel, in any order
					P v = P(normal(g)), next = v;
					++next;
					const double half = 0.5 * (double(next) - double(v));
					if (v.isnar() || next.isnar() || double(P(half)) != half) continue;
					std::vector<P> x{ v, P(half), P(std::ldexp(g() % 2 ? 1.0 : -1.0, -int(g() % (P::nbits - 2)) * (1 << P::es))) };
					if (g() % 4 == 0) x.pop_back();
					for (u64 k = g() % 20; k > 0; --k) { const P big = value(3); if (big.isnar()) continue; x.push_back(big); x.push_back(-big); }
					std::shuffle(x.begin(), x.end(), g);
					quire<P> q; for (const P& e : x) q += e;
					const P total = quire_resolve(q);
					got = batch::fused_sum(x.size(), x.data());
					same(name.c_str(), "sum near a tie", 1, &got, &total);
				}
			}
			const std::size_t M = g() % 12, C = g() % 20, K = g() % 40, gap = g() % 3;
			std::vector<P> a(M * K + 1), b(K * C + 1), c(C + 1), out(M * (C + gap) + 1), want(out.size());
			for (auto& x : a) x = value(1);
			for (auto& x : b) x = value(2);
			for (auto& x : c) x = value(1);
			const bool ta = g() % 2, tb = g() % 2, addend = g() % 2;
			const batch::matrix_view<P> A{ a.data(), ta ? 1 : std::ptrdiff_t(K), ta ? std::ptrdiff_t(M) : 1 }, B{ b.data(), tb ? 1 : std::ptrdiff_t(C), tb ? std::ptrdiff_t(K) : 1 };
			batch::matmul(M, C, K, A, B, addend ? c.data() : nullptr, out.data(), C + gap);
			for (std::size_t i = 0; i < M; ++i) for (std::size_t l = 0; l < C; ++l) {
				quire<P> q; if (addend) q = c[l];
				for (std::size_t k = 0; k < K; ++k) q += quire_mul(A(i, k), B(k, l));
				want[i * (C + gap) + l] = quire_resolve(q);
			}
			same(name.c_str(), "matmul", out.size(), out.data(), want.data());
		});
		std::printf("%s dot and matmul: %llu failures, left to the quire: %llu random dot products and %llu near a tie\n", name.c_str(), (unsigned long long)g_failures.load(), (unsigned long long)g_undecided.load(), (unsigned long long)g_close.load()); std::fflush(stdout);
	}
	static inline std::atomic<u64> g_undecided{0}, g_close{0};
};

int main(int argc, char** argv) {
	std::string only;
	for (int i = 1; i < argc; ++i) {
		const std::string s = argv[i];
		if (s.rfind("threads=", 0) == 0) g_threads = unsigned(std::stoul(s.substr(8)));
		else if (s.rfind("every=", 0) == 0) g_every = std::max(1ull, std::stoull(s.substr(6)));
		else if (s.rfind("scale=", 0) == 0) g_scale = std::max(1ull, std::stoull(s.substr(6)));
		else only = s;
	}
	using b8 = std::uint8_t; using b16 = std::uint16_t; using b32 = std::uint32_t;
	// compiled with -DSIZE=8, 16 or 32 the program knows only that size, and with -DSIZE=0 only sums and conversions
#if !defined(SIZE) || SIZE == 8
	if (only.empty() || only == "8")  { Check<8, 0, b8>::all(); Check<8, 1, b8>::all(); Check<8, 2, b8>::all(); Check<8, 3, b8>::all(); }
#endif
#if !defined(SIZE) || SIZE == 16
	if (only.empty() || only == "16") { Check<16, 0, b8>::all(); Check<16, 1, b8>::all(); Check<16, 2, b8>::all(); Check<16, 3, b8>::all(); Check<16, 2, b16>::all(); }
#endif
#if !defined(SIZE) || SIZE == 32
	if (only.empty() || only == "32") { Check<32, 0, b8>::all(); Check<32, 1, b8>::all(); Check<32, 2, b8>::all(); Check<32, 3, b8>::all(); Check<32, 2, b32>::all(); }
#endif
#if !defined(SIZE) || SIZE == 0
	if (only.empty() || only == "float") { Check<8, 0, b8>::from_native(); Check<8, 2, b8>::from_native(); Check<16, 1, b8>::from_native(); Check<16, 2, b8>::from_native(); Check<32, 2, b8>::from_native(); }
	if (only.empty() || only == "dot") { Check<8, 0, b8>::sums(); Check<8, 2, b8>::sums(); Check<16, 1, b8>::sums(); Check<16, 2, b8>::sums(); Check<32, 2, b8>::sums(); Check<32, 2, b32>::sums(); }
#endif
	std::printf("%s: %.2e results\n", g_failures ? "FAILED" : "array operations identical", double(g_compared));
	return g_failures ? 1 : 0;
}
