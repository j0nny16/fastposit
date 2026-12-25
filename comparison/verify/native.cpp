// native.cpp: does posit_native return the bits of posit_word? Compared directly on encodings.
//
// Operands are built with posit_word only, so a wrong posit_native cannot steer its own test.
//
//   native [threads=5] [scale=1] [kind=uniform|one|tie|edge] [config=32,2] [op=add] [all]
//
// Per configuration and operand kind, scale * 1e9 operations for 32,2 and scale * 1e8 for the others.
// Prints the first difference and exits with 1; "all" goes on and reports the first difference of
// every (configuration, operation).
//
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <universal/number/posit/posit_native.hpp>
#include "operands.hpp"

namespace pn = sw::universal::posit_native;

static unsigned g_threads = 5;
static double g_scale = 1.0;
static bool g_all = false;
static std::mutex g_print;
static std::set<std::string> g_failed;   // "config op"
static std::atomic<bool> g_any{false};

static void failure(const char* config, int op, Kind kind, u64 a, u64 b, u64 c, u64 d, u64 want, u64 got, const std::string& extra = "") {
	std::lock_guard<std::mutex> lock(g_print);
	g_any = true;
	const std::string key = std::string(config) + " " + op_name[op];
	if (!g_failed.insert(key).second) return;
	std::printf("FAIL posit<%s> %s%s kind=%s: a=%llx b=%llx c=%llx d=%llx posit_word %llx posit_native %llx\n", config, op_name[op], extra.c_str(), kind_name[kind],
		(unsigned long long)a, (unsigned long long)b, (unsigned long long)c, (unsigned long long)d, (unsigned long long)want, (unsigned long long)got);
	std::fflush(stdout);
	if (!g_all) std::_Exit(1);
}

#if !defined(CONFIGS)     // a shorter list on the command line builds faster
#define CONFIGS(X) X(32,0) X(32,1) X(32,2) X(32,3) X(31,1) X(30,2) X(29,2) X(28,1) X(27,0) X(26,2) X(24,1) X(20,1) X(16,1) X(16,2) X(16,3) X(8,2)
#endif

// the source encoding of a conversion to <n, e>
template<unsigned nbits, unsigned es, unsigned n, unsigned e>
static void convert_one(const char* name, Kind kind, Rng& r) {
	using G = Gen<nbits, es>;
	u32 a, b, c, d;
	double x;
	if (kind == tie) a = G::step(G::from(Gen<n, e>::tie_value(r)), r.between(-1, 1));
	else G::operands(kind, CONVERT, r, a, b, c, d, x);
	const u32 want = u32(pw::convert<n, e, nbits, es>(a));
	const u32 got = pn::convert<n, e, nbits, es>(a);
	if (want != got) failure(name, CONVERT, kind, a, 0, 0, 0, want, got, " to <" + std::to_string(n) + "," + std::to_string(e) + ">");
}

template<unsigned nbits, unsigned es>
static constexpr bool has(int op) {
	if (op == FMA) return pn::fused<nbits, es>;
	if (op == FMMA) return pn::fused<nbits, es>;
	return true;
}

// count operations of one kind; returns the number compared
template<unsigned nbits, unsigned es, Op op>
static void batch(const char* name, Kind kind, Rng& r, u64 count) {
	using G = Gen<nbits, es>;
	static_assert(pn::supported<nbits, es>);
	if constexpr (op == CONVERT) {
		using F = void (*)(const char*, Kind, Rng&);
		static constexpr F to[] = {
#define TO(n, e) &convert_one<nbits, es, n, e>,
			CONFIGS(TO)
#undef TO
		};
		for (u64 i = 0; i < count; ++i) to[i % (sizeof(to) / sizeof(to[0]))](name, kind, r);
	}
	else if constexpr (has<nbits, es>(op)) {
		for (u64 i = 0; i < count; ++i) {
			u32 a = 0, b = 0, c = 0, d = 0;
			double x = 0;
			G::operands(kind, op, r, a, b, c, d, x);
			u32 want, got;
			if constexpr (op == ADD) { want = u32(pw::add<nbits, es>(a, b)); got = pn::add<nbits, es>(a, b); }
			else if constexpr (op == SUB) { want = u32(pw::sub<nbits, es>(a, b)); got = pn::sub<nbits, es>(a, b); }
			else if constexpr (op == MUL) { want = u32(pw::mul<nbits, es>(a, b)); got = pn::mul<nbits, es>(a, b); }
			else if constexpr (op == DIV) { want = u32(pw::div<nbits, es>(a, b)); got = pn::div<nbits, es>(a, b); }
			else if constexpr (op == SQRT) { want = u32(pw::sqrt<nbits, es>(a)); got = pn::sqrt<nbits, es>(a); b = 0; }
			else if constexpr (op == FMA) { want = u32(pw::fma<nbits, es>(a, b, c)); got = pn::fma<nbits, es>(a, b, c); }
			else if constexpr (op == FMMA) { want = u32(pw::fmma<nbits, es>(a, b, c, d)); got = pn::fmma<nbits, es>(a, b, c, d); }
			else {
				want = ref_from_double<nbits, es>(x); got = pn::from_double<nbits, es>(x);
				a = 0;
			}
			if constexpr (op <= DIV && pn::tabulated<nbits>) {
				const u32 computed = pn::compute<static_cast<pn::operation>(op), nbits, es>(a, b);
				if (computed != want) [[unlikely]] failure(name, op, kind, a, b, 0, 0, want, computed, " by compute<>");
			}
			if (want != got) [[unlikely]] {
				if constexpr (op == FROM_DOUBLE) failure(name, op, kind, std::bit_cast<u64>(x), 0, 0, 0, want, got, " (a = bits of the double)");
				else failure(name, op, kind, a, (op == SQRT) ? 0 : b, (op == FMA || op == FMMA) ? c : 0, (op == FMMA) ? d : 0, want, got);
			}
		}
	}
}

template<unsigned nbits, unsigned es>
static u64 run_config(Kind kind, int only_op, u64 job, u64 count) {
	static const std::string name = std::to_string(nbits) + "," + std::to_string(es);
	Rng r(job * 1000003u + nbits * 131u + es * 7u + unsigned(kind) * 100003u);
	const int op = int(job % OPS);
	if (only_op >= 0 && op != only_op) return 0;
	if (!has<nbits, es>(op)) return 0;
	switch (op) {
	case ADD: batch<nbits, es, ADD>(name.c_str(), kind, r, count); break;
	case SUB: batch<nbits, es, SUB>(name.c_str(), kind, r, count); break;
	case MUL: batch<nbits, es, MUL>(name.c_str(), kind, r, count); break;
	case DIV: batch<nbits, es, DIV>(name.c_str(), kind, r, count); break;
	case SQRT: batch<nbits, es, SQRT>(name.c_str(), kind, r, count); break;
	case FMA: batch<nbits, es, FMA>(name.c_str(), kind, r, count); break;
	case FMMA: batch<nbits, es, FMMA>(name.c_str(), kind, r, count); break;
	case FROM_DOUBLE: batch<nbits, es, FROM_DOUBLE>(name.c_str(), kind, r, count); break;
	default: batch<nbits, es, CONVERT>(name.c_str(), kind, r, count); break;
	}
	return count;
}

static_assert(int(pn::operation::add) == ADD && int(pn::operation::sub) == SUB && int(pn::operation::mul) == MUL && int(pn::operation::div) == DIV);
static_assert(pn::tabulated<8> == (POSIT_OPERATION_TABLES != 0));

template<unsigned nbits, unsigned es, Op op>
static u64 every_pair_of() {
	static const std::string name = std::to_string(nbits) + "," + std::to_string(es);
	constexpr u32 count = u32(1) << nbits;
	for (u32 a = 0; a < count; ++a) for (u32 b = 0; b < count; ++b) {
		u32 want, got;
		if constexpr (op == ADD) { want = u32(pw::add<nbits, es>(a, b)); got = pn::add<nbits, es>(a, b); }
		else if constexpr (op == SUB) { want = u32(pw::sub<nbits, es>(a, b)); got = pn::sub<nbits, es>(a, b); }
		else if constexpr (op == MUL) { want = u32(pw::mul<nbits, es>(a, b)); got = pn::mul<nbits, es>(a, b); }
		else { want = u32(pw::div<nbits, es>(a, b)); got = pn::div<nbits, es>(a, b); }
		const u32 computed = pn::compute<static_cast<pn::operation>(op), nbits, es>(a, b);
		if (got != want) failure(name.c_str(), op, edge, a, b, 0, 0, want, got, " (every pair)");
		if (computed != want) failure(name.c_str(), op, edge, a, b, 0, 0, want, computed, " by compute<> (every pair)");
	}
	return 2 * u64(count) * count;
}
template<unsigned nbits, unsigned es>
static u64 every_pair(int only_op) {
	u64 n = 0;
	if (only_op < 0 || only_op == ADD) n += every_pair_of<nbits, es, ADD>();
	if (only_op < 0 || only_op == SUB) n += every_pair_of<nbits, es, SUB>();
	if (only_op < 0 || only_op == MUL) n += every_pair_of<nbits, es, MUL>();
	if (only_op < 0 || only_op == DIV) n += every_pair_of<nbits, es, DIV>();
	return n;
}

int main(int argc, char** argv) {
	std::string only_config;
	int only_kind = -1, only_op = -1;
	for (int i = 1; i < argc; ++i) {
		const std::string s = argv[i];
		const auto eq = s.find('=');
		const std::string key = s.substr(0, eq), v = (eq == std::string::npos) ? "" : s.substr(eq + 1);
		if (key == "threads") g_threads = unsigned(std::stoul(v));
		else if (key == "scale") g_scale = std::stod(v);
		else if (key == "config") only_config = v;
		else if (key == "kind") { for (int k = 0; k < KINDS; ++k) if (v == kind_name[k]) only_kind = k; if (only_kind < 0) return 2; }
		else if (key == "op") { for (int k = 0; k < OPS; ++k) if (v == op_name[k]) only_op = k; if (only_op < 0) return 2; }
		else if (key == "all") g_all = true;
		else { std::printf("unknown argument %s\n", s.c_str()); return 2; }
	}
	static const struct { const char* name; u64 (*run)(Kind, int, u64, u64); int ops; bool main_; } table[] = {
#define ENTRY(n, e) { #n "," #e, &run_config<n, e>, 7 + int(has<n, e>(FMA)) + int(has<n, e>(FMMA)), n == 32 && e == 2 },
		CONFIGS(ENTRY)
#undef ENTRY
	};
	const auto t0 = std::chrono::steady_clock::now();
	u64 total = 0;
	std::printf("native: __FMA__ %s, supported(32,2) %d, scale %g\n",
#if defined(__FMA__)
		"yes",
#else
		"no",
#endif
		int(pn::supported<32, 2>), g_scale);
	if (only_config.empty() && only_kind < 0) {   // the tables: all sizes up to 8 bits have them
		const u64 n = every_pair<3, 0>(only_op) + every_pair<4, 1>(only_op) + every_pair<5, 2>(only_op) + every_pair<6, 3>(only_op)
			+ every_pair<7, 1>(only_op) + every_pair<8, 0>(only_op) + every_pair<8, 1>(only_op) + every_pair<8, 2>(only_op);
		total += n;
		std::printf("every pair up to 8 bits, by table and by compute<>: %llu operations\n", (unsigned long long)n);
		std::fflush(stdout);
	}
	for (const auto& cfg : table) {
		if (!only_config.empty() && only_config != cfg.name) continue;
		for (int k = 0; k < KINDS; ++k) {
			if (only_kind >= 0 && k != only_kind) continue;
			const double target = g_scale * (cfg.main_ ? 1e9 : 1e8);
			const u64 per_op = u64(target / (only_op >= 0 ? 1 : cfg.ops)) + 1;
			const u64 chunk = 16384, rounds = per_op / chunk + 1;
			std::atomic<u64> next{0}, done{0};
			const auto start = std::chrono::steady_clock::now();
			std::vector<std::thread> pool;
			for (unsigned t = 0; t < g_threads; ++t) pool.emplace_back([&] {
				for (u64 job; (job = next++) < rounds * OPS;) done += cfg.run(Kind(k), only_op, job, chunk);
			});
			for (auto& t : pool) t.join();
			total += done;
			std::printf("%-5s %-8s %12llu operations  %.1f s\n", cfg.name, kind_name[k], (unsigned long long)done.load(),
				std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
			std::fflush(stdout);
		}
	}
	const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
	std::printf("%s: %llu operations, %zu (configuration, operation) pairs differ, %.1f s\n", g_any ? "FAILED" : "identical", (unsigned long long)total, g_failed.size(), s);
	return g_any ? 1 : 0;
}
