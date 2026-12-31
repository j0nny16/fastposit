// verify.cpp: is every result of the fork the bit pattern upstream computes?
//
//   verify small              every pair of every configuration up to 10 bits, every value of every unary
//                             operation up to 20 bits, and samples of everything else   (about 30 s)
//   verify pairs 16,1 add     all 2^32 operand pairs of one 16-bit operation
//   verify values 32,2 sqrt   all 2^32 operands of one unary operation
//   verify sample 32,2 add 1e9   random and structured operands
//   threads=16
#include <atomic>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <mutex>
#include <random>
#include <thread>
#include <vector>
#include "side.hpp"

using i64 = std::int64_t;
static unsigned g_threads = 16;
static std::atomic<u64> g_failures{0};
static std::mutex g_print;

static unsigned nbits_of(const std::string& config) { return unsigned(std::stoul(config)); }

static constexpr std::size_t B = 1024;
struct Block { u64 a[B], b[B], c[B], d[B], x[B], y[B]; };

static void compare(const std::string& config, const std::string& op, Fn ref, Fn fk, Block& t, std::size_t n) {
	ref(t.a, t.b, t.c, t.d, t.x, n);
	fk(t.a, t.b, t.c, t.d, t.y, n);
	if (std::memcmp(t.x, t.y, n * sizeof(u64)) == 0) return;
	for (std::size_t i = 0; i < n; ++i) {
		if (t.x[i] == t.y[i]) continue;
		if (g_failures++ < 20) {
			std::lock_guard<std::mutex> lock(g_print);
			std::printf("FAIL posit<%s> %s: a=%llx b=%llx c=%llx d=%llx upstream %llx fork %llx\n", config.c_str(), op.c_str(),
				(unsigned long long)t.a[i], (unsigned long long)t.b[i], (unsigned long long)t.c[i], (unsigned long long)t.d[i],
				(unsigned long long)t.x[i], (unsigned long long)t.y[i]);
		}
	}
}

// run job(k) for k in [0, jobs) on all threads
static void parallel(u64 jobs, const std::function<void(u64, Block&)>& job) {
	std::atomic<u64> next{0};
	std::vector<std::thread> pool;
	for (unsigned t = 0; t < g_threads; ++t) pool.emplace_back([&] {
		auto block = std::make_unique<Block>();
		for (u64 k; (k = next++) < jobs && g_failures < 1000;) job(k, *block);
	});
	for (auto& t : pool) t.join();
}

static Fn find(const Library& lib, const std::string& config, const std::string& op) {
	auto c = lib.find(config);
	if (c == lib.end()) { std::printf("no configuration %s\n", config.c_str()); std::exit(2); }
	auto f = c->second.ops.find(op);
	if (f == c->second.ops.end()) { std::printf("no operation %s\n", op.c_str()); std::exit(2); }
	return f->second;
}

// operand generator: uniform encodings, encodings close to each other in magnitude (cancellation), and
// encodings with few fraction bits set (ties)
struct Draw {
	std::mt19937_64 rng;
	unsigned nbits;
	u64 mask;
	Draw(u64 seed, unsigned n) : rng(seed), nbits(n), mask(n == 64 ? ~0ull : (1ull << n) - 1) {}
	u64 one() {
		const u64 r = rng();
		switch (r >> 62) {
		case 0: return r & mask;                                                     // any encoding
		case 1: return (r & mask) & (mask << ((r >> 50) % nbits));                   // trailing zeros: ties, powers of two
		case 2: { const u64 near = (r & ((1ull << (nbits / 2)) - 1)) + (1ull << (nbits - 2)) - (1ull << (nbits / 2 - 1)); return ((r >> 61) & 1 ? -near : near) & mask; }   // about +-1
		default: { const u64 tail = ((r >> 40) & 7) - 3; return ((mask << ((r >> 50) % nbits)) + tail) & mask; }   // around the regime steps
		}
	}
	u64 related(u64 a) {   // close to a, or to -a
		const u64 r = rng();
		const u64 v = a + (r & 15) - 7;
		return ((r >> 8) & 1 ? -v : v) & mask;
	}
	u64 integer64() {   // any size and sign; half of them next to a tie: a few bits, the last one set, then zeros, and one more or less
		u64 v = rng() >> (rng() % 64);
		const u64 r = rng();
		if (r & 2) {
			const unsigned bits = 1 + unsigned((r >> 8) % 32), size = bits + unsigned((r >> 16) % (65 - bits));
			v = ((rng() | (1ull << 63)) >> (64 - bits) | 1u) << (size - bits);
			v += (r >> 32) % 3 - 1;
		}
		return (r & 1) ? -v : v;
	}
	u64 ieee64() {
		const u64 r = rng();
		const u64 e = 1023 + (r >> 40) % 600 - 300;
		u64 f = rng() >> 12;
		if (r & 1) f &= ~0ull << (rng() % 53);
		if (r & 2) f |= (1ull << (rng() % 53)) - 1;
		f &= (1ull << 52) - 1;
		if ((r & 0xff00) == 0) return rng();
		return ((r >> 5) & 1) << 63 | e << 52 | f;
	}
};

static void sample(const std::string& config, const std::string& op, u64 count, u64 seed = 1) {
	const Fn ref = find(reference(), config, op), fk = find(candidate(), config, op);
	const unsigned nbits = nbits_of(config);
	parallel((count + B - 1) / B, [&](u64 k, Block& t) {
		Draw g(seed * 1000003 + k, nbits);
		for (std::size_t i = 0; i < B; ++i) {
			if (op == "from_double") { t.a[i] = g.ieee64(); t.b[i] = t.c[i] = t.d[i] = 0; continue; }
			if (op == "from_long_double") {
				const u64 e = g.rng();
				u64 m = g.rng() | (1ull << 63);
				if (e & 1) m &= ~0ull << (g.rng() % 64);
				if (e & 2) m |= (1ull << (g.rng() % 63)) - 1;
				t.a[i] = m; t.b[i] = ((e >> 8) & 1) << 15 | (16383 + (e >> 16) % 600 - 300); t.c[i] = t.d[i] = 0;
				if ((e >> 40) % 256 == 0) t.b[i] = (e & 0x8000) | ((e >> 48) % 0x7fff);   // the whole range
				continue;
			}
			if (op == "from_float" || op == "from_int" || op == "from_uint") { t.a[i] = g.rng() >> (32 + (g.rng() % 32)); t.b[i] = t.c[i] = t.d[i] = 0; if (g.rng() & 1) t.a[i] = u32(-t.a[i]); continue; }
			if (op == "from_int64" || op == "from_uint64" || op == "from_short" || op == "from_char") { t.a[i] = g.integer64(); t.b[i] = t.c[i] = t.d[i] = 0; continue; }
			t.a[i] = g.one();
			t.b[i] = (i % 4 == 0) ? g.related(t.a[i]) : g.one();
			t.c[i] = (i % 8 == 1) ? g.related(t.a[i]) : g.one();
			if (op == "pow_double") { double y = double(i64(g.rng())) * 0x1p-60; if (i & 1) y = std::round(y * 4) / 4; if (i % 64 == 9) y = (g.rng() & 1) ? INFINITY : -INFINITY; if (i % 256 == 11) y = NAN; std::memcpy(&t.b[i], &y, 8); }
			t.d[i] = (i % 8 == 2) ? g.related(t.c[i]) : (i % 8 == 3) ? g.related(t.a[i]) : g.one();
			if (i % 16 == 5 && op == "fma") {   // a * b + c near zero: c = -(a * b), one step around it
				u64 m; ref == nullptr ? void() : find(reference(), config, "mul")(&t.a[i], &t.b[i], &t.c[i], &t.d[i], &m, 1);
				t.c[i] = (-m + (g.rng() % 3) - 1) & g.mask;
			}
		}
		compare(config, op, ref, fk, t, B);
	});
}

static void pairs(const std::string& config, const std::string& op) {
	const Fn ref = find(reference(), config, op), fk = find(candidate(), config, op);
	const unsigned nbits = nbits_of(config);
	const u64 N = 1ull << nbits;
	parallel(N, [&](u64 a, Block& t) {
		for (std::size_t i = 0; i < B; ++i) { t.a[i] = a; t.c[i] = t.d[i] = 0; }
		for (u64 b = 0; b < N; b += B) {
			const std::size_t n = std::size_t(std::min<u64>(B, N - b));
			for (std::size_t i = 0; i < n; ++i) t.b[i] = b + i;
			compare(config, op, ref, fk, t, n);
		}
	});
}

static void values(const std::string& config, const std::string& op, unsigned operand_bits) {
	const Fn ref = find(reference(), config, op), fk = find(candidate(), config, op);
	const u64 N = 1ull << operand_bits;
	parallel((N + B - 1) / B, [&](u64 k, Block& t) {
		const std::size_t n = std::size_t(std::min<u64>(B, N - k * B));
		for (std::size_t i = 0; i < n; ++i) { t.a[i] = k * B + i; t.b[i] = t.c[i] = t.d[i] = 0; }
		compare(config, op, ref, fk, t, n);
	});
}

static void triples(const std::string& config, const std::string& op) {   // every triple, 8 bits at most
	const Fn ref = find(reference(), config, op), fk = find(candidate(), config, op);
	const u64 N = 1ull << nbits_of(config);
	parallel(N * N, [&](u64 k, Block& t) {
		for (std::size_t i = 0; i < N; ++i) { t.a[i] = k / N; t.b[i] = k % N; t.c[i] = i; t.d[i] = (k * 7 + i) % N; }
		compare(config, op, ref, fk, t, std::size_t(N));
	});
}

static void dots(const std::string& config, u64 count) {
	const unsigned nbits = nbits_of(config);
	for (const auto& [name, ref] : reference().at(config).dots) {
		const DotFn fk = candidate().at(config).dots.at(name);
		parallel(count, [&, ref = ref, name = name](u64 k, Block& t) {
			Draw g(77 + k, nbits);
			const std::size_t n = 1 + std::size_t(g.rng() % (k % 8 == 0 ? 300 : 12));
			for (std::size_t i = 0; i < n; ++i) {
				t.a[i] = g.one(); t.b[i] = g.one();
				if (k % 8 == 3) {   // the largest posits, mostly of one sign: the sum overflows a small quire
					t.a[i] = (g.mask >> 1) - g.rng() % 2; t.b[i] = (g.mask >> 1) - g.rng() % 2;
					if (g.rng() % 8 == 0) t.a[i] = -t.a[i] & g.mask;
				}
				// cancel what went before: the sum passes through zero and tiny values
				if (i > 0 && k % 8 != 3 && g.rng() % 3 == 0) { const std::size_t j = std::size_t(g.rng() % i); t.a[i] = -t.a[j] & g.mask; t.b[i] = t.b[j]; if (g.rng() & 1) t.b[i] = g.related(t.b[j]) ; }
				if (k % 16 != 0) { const u64 nar = 1ull << (nbits - 1); if (t.a[i] == nar) t.a[i] = 1; if (t.b[i] == nar) t.b[i] = 1; }
			}
			const u64 x = ref(t.a, t.b, n), y = fk(t.a, t.b, n);
			if (x != y && g_failures++ < 20) {
				std::lock_guard<std::mutex> lock(g_print);
				std::printf("FAIL posit<%s> %s of %zu, case %llu: upstream %llx fork %llx\n", config.c_str(), name.c_str(), n, (unsigned long long)k, (unsigned long long)x, (unsigned long long)y);
			}
		});
	}
}

static const std::vector<std::string> binary = {"add", "sub", "mul", "div", "less"};
static const std::vector<std::string> ternary = {"fma", "fam", "fmma"};
static const std::vector<std::string> unary = {"neg", "abs", "sqrt", "reciprocal", "to_double", "to_float", "to_long_double", "to_int", "to_int64", "to_uint", "to_uint64",
	"flags", "scale", "next", "previous", "to_p8e0", "to_p8e2", "to_p16e1", "to_p16e2", "to_p32e2"};
static const std::vector<std::string> from = {"from_double", "from_float", "from_int", "from_int64", "from_uint64", "from_uint", "from_short", "from_char", "from_long_double"};

int main(int argc, char** argv) {
	std::vector<std::string> w;
	for (int i = 1; i < argc; ++i) {
		if (std::strncmp(argv[i], "threads=", 8) == 0) g_threads = unsigned(std::atoi(argv[i] + 8));
		else w.push_back(argv[i]);
	}
	const auto t0 = std::chrono::steady_clock::now();
	if (w.empty()) { std::printf("see the comment at the top of verify.cpp\n"); return 2; }
	u64 checked = 0;
	if (w[0] == "math") {   // every function of the math library: every operand up to 16 bits, samples of the rest
		const u64 count = w.size() > 1 ? u64(std::atof(w[1].c_str())) : 100000;
		for (const auto& [config, side] : reference()) {
			for (const auto& [op, unused] : side.ops) {
				const bool two = op == "atan2" || op == "hypot" || op == "fmod" || op == "remainder" || op == "min" || op == "max" || op == "copysign" || op == "nextafter" || op.substr(0, 3) == "pow";
				(void)unused;
				if (!two && nbits_of(config) <= 16) values(config, op, nbits_of(config)); else sample(config, op, count);
				++checked;
			}
		}
	}
	else if (w[0] == "small") {
		const u64 count = w.size() > 1 ? u64(std::atof(w[1].c_str())) : 2000000;
		for (const auto& [config, side] : reference()) {
			const unsigned nbits = nbits_of(config);
			for (const auto& op : binary) { if (nbits <= 10) pairs(config, op); else sample(config, op, count); ++checked; }
			for (const auto& op : ternary) { if (nbits <= 6) triples(config, op); else sample(config, op, count); ++checked; }
			for (const auto& op : unary) { if (nbits <= 20) values(config, op, nbits); else sample(config, op, count); ++checked; }
			for (const auto& op : from) { sample(config, op, count); ++checked; }
			dots(config, count / 100); checked += side.dots.size();
			if (g_failures) std::printf("posit<%s>: %llu failures so far\n", config.c_str(), (unsigned long long)g_failures.load());
		}
	}
	else if (w[0] == "pairs" && w.size() == 3) { pairs(w[1], w[2]); ++checked; }
	else if (w[0] == "triples" && w.size() == 3) { triples(w[1], w[2]); ++checked; }
	else if (w[0] == "values" && w.size() == 3) { values(w[1], w[2], w[2] == "from_float" || w[2] == "from_int" || w[2] == "from_uint" ? 32 : nbits_of(w[1])); ++checked; }
	else if (w[0] == "sample" && w.size() == 4) { sample(w[1], w[2], u64(std::atof(w[3].c_str())), 99); ++checked; }
	else if (w[0] == "dots" && w.size() == 3) { dots(w[1], u64(std::atof(w[2].c_str()))); checked += reference().at(w[1]).dots.size(); }
	else { std::printf("unknown command\n"); return 2; }
	const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
	std::string what;
	for (const auto& x : w) what += x + " ";
	std::printf("%s%s: %llu operations compared, %llu failures, %.1f s\n", what.c_str(), g_failures ? "FAILED" : "identical", (unsigned long long)checked, (unsigned long long)g_failures.load(), s);
	return g_failures ? 1 : 0;
}
