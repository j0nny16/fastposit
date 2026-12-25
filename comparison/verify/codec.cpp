// codec.cpp: the vector conversions of batch/vector_codec.hpp against the scalar ones, which verify.cpp
// holds against upstream.
//   - decoding: every encoding
//   - from float: every float
//   - from double: around every rounding boundary of every posit: the boundary itself (a tie), its two
//     neighbors in double precision, and random doubles
// usage: codec [8|16|32] [threads=20] [parts=16] [every=1]      parts=1 takes every 32-bit posit, not every 16th block;
//        every=100 one block in 100 of everything, for sanitizers
#include <atomic>
#include <bit>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <thread>
#include <vector>
#include <universal/number/posit/posit.hpp>
#include <universal/number/posit/batch/vector_codec.hpp>

using namespace sw::universal;
using u32 = std::uint32_t; using u64 = std::uint64_t;
static unsigned g_threads = 20;
static u64 g_parts = 16, g_every = 1;
static std::atomic<u64> g_failures{0};

template<class F> static void parallel(u64 jobs, F job) {
	std::atomic<u64> next{0};
	std::vector<std::thread> pool;
	for (unsigned t = 0; t < g_threads; ++t) pool.emplace_back([&] { for (u64 k; (k = g_every * next++) < jobs && g_failures < 100;) job(k); });
	for (auto& t : pool) t.join();
}
template<unsigned nbits, unsigned es> static void fail(const char* what, u64 in, u64 want, u64 got) {
	if (g_failures++ < 20) std::printf("FAIL posit<%u,%u> %s: in %llx scalar %llx vector %llx\n", nbits, es, what, (unsigned long long)in, (unsigned long long)want, (unsigned long long)got);
}
template<class To, class From> static To cast(From v) { To t; static_assert(sizeof t == sizeof v); std::memcpy(&t, &v, sizeof t); return t; }

template<unsigned nbits, unsigned es> struct Check {
	using P = posit<nbits, es>;
	static constexpr std::size_t N = 1024;
	using Raw = std::conditional_t<nbits == 8, std::uint8_t, std::conditional_t<nbits == 16, std::uint16_t, u32>>;
	static P p(u64 u) { P x; x.setbits(u); return x; }

	POSIT_AVX2 static void vector_decode_ps(const Raw* u, float* f) {
		if constexpr (posit_batch::fits_float<nbits, es>) for (std::size_t i = 0; i < N; i += 8) _mm256_storeu_ps(f + i, posit_batch::decode_ps<nbits, es>(posit_batch::load_encodings<nbits>(u + i)));
	}
	POSIT_AVX2 static void vector_decode_pd(const Raw* u, double* d) {
		for (std::size_t i = 0; i < N; i += 8) { const auto r = posit_batch::decode_pd<nbits, es>(posit_batch::load_encodings<nbits>(u + i)); _mm256_storeu_pd(d + i, r.lo); _mm256_storeu_pd(d + i + 4, r.hi); }
	}
	POSIT_AVX2 static void vector_encode_ps(const float* f, Raw* u) {
		if constexpr (nbits <= 16) for (std::size_t i = 0; i < N; i += 8) posit_batch::store_encodings<nbits>(u + i, posit_batch::encode_ps<nbits, es>(_mm256_loadu_ps(f + i)));
	}
	POSIT_AVX2 static void vector_encode_pd(const double* d, Raw* u) {
		for (std::size_t i = 0; i < N; i += 8) posit_batch::store_encodings<nbits>(u + i, posit_batch::encode_pd<nbits, es>(_mm256_loadu_pd(d + i), _mm256_loadu_pd(d + i + 4)));
	}

	static void decode_all() {
		parallel(((1ull << nbits) + N - 1) / N, [](u64 k) {
			Raw u[N]; float f[N]; double d[N];
			for (std::size_t i = 0; i < N; ++i) u[i] = Raw(k * N + i);
			vector_decode_ps(u, f); vector_decode_pd(u, d);
			for (std::size_t i = 0; i < N; ++i) {
				const P x = p(u[i]);
				if (x.isnar()) { if (!std::isnan(d[i]) || (nbits <= 16 && !std::isnan(f[i]))) fail<nbits, es>("decode NaR", u[i], 0, cast<u64>(d[i])); continue; }
				if (cast<u64>(double(x)) != cast<u64>(d[i])) fail<nbits, es>("decode_pd", u[i], cast<u64>(double(x)), cast<u64>(d[i]));
				if constexpr (nbits <= 16) if (cast<u32>(float(x)) != cast<u32>(f[i])) fail<nbits, es>("decode_ps", u[i], cast<u32>(float(x)), cast<u32>(f[i]));
			}
		});
	}
	static void floats_all() {
		if constexpr (nbits <= 16) parallel((1ull << 32) / N, [](u64 k) {
			Raw u[N]; float f[N];
			for (std::size_t i = 0; i < N; ++i) f[i] = cast<float>(u32(k * N + i));
			vector_encode_ps(f, u);
			for (std::size_t i = 0; i < N; ++i) if (P(f[i]).encoding() != u[i]) fail<nbits, es>("encode_ps", cast<u32>(f[i]), P(f[i]).encoding(), u[i]);
		});
	}
	static void check_doubles(const double* d) {
		Raw u[N];
		vector_encode_pd(d, u);
		for (std::size_t i = 0; i < N; ++i) if (P(d[i]).encoding() != u[i]) fail<nbits, es>("encode_pd", cast<u64>(d[i]), P(d[i]).encoding(), u[i]);
	}
	// the value of an encoding of nbits + 1 bits, read directly from its fields
	static double finer(u64 u) {
		constexpr unsigned n = nbits + 1;
		const u64 mask = (1ull << n) - 1;
		const bool negative = (u >> (n - 1)) & 1;
		const u64 magnitude = (negative ? 0 - u : u) & mask;
		if (magnitude == 0) return 0.0;
		if (negative && u == (1ull << (n - 1))) return NAN;
		const u64 y = magnitude << (65 - n);                                  // the regime on top
		const bool ones = y >> 63;
		const int run = std::countl_zero(ones ? ~y : y);
		const u64 rest = (y << run) << 1;
		const long long k = ones ? run - 1 : -run;
		const u64 bits = (u64(k) << (52 + es)) + (rest >> (12 - es)) + (1023ull << 52);
		return cast<double>(bits | u64(negative) << 63);
	}
	// around the boundary between any two neighboring posits, which is the posit of nbits + 1 bits between
	// them, and around the posits themselves. part of parts: every parts-th block, for 32 bits
	static void doubles(u64 parts) {
		parallel((1ull << (nbits + 1)) / 256 / parts, [parts](u64 k) {
			double d[N];
			const u64 block = k * parts + (k * 7) % parts;
			for (std::size_t i = 0; i < 256; ++i) {
				const double v = finer(block * 256 + i);
				d[4 * i] = v; d[4 * i + 1] = cast<double>(cast<u64>(v) + 1); d[4 * i + 2] = cast<double>(cast<u64>(v) - 1);
				d[4 * i + 3] = cast<double>(cast<u64>(v) ^ (k * 0x9e3779b97f4a7c15ull >> 12));
			}
			check_doubles(d);
		});
		parallel(20000, [](u64 k) {
			std::mt19937_64 g(k); double d[N];
			for (std::size_t i = 0; i < N; ++i) d[i] = cast<double>(g());
			d[1] = 0.0; d[2] = -0.0; d[3] = INFINITY; d[4] = -INFINITY; d[5] = NAN; d[6] = 5e-324; d[7] = -5e-324; d[8] = 1.7976931348623157e308; d[9] = -d[8];
			check_doubles(d);
		});
	}
	static void all() {
		const auto t0 = std::chrono::steady_clock::now();
		decode_all(); floats_all(); doubles(nbits == 32 ? g_parts : 1);
		std::printf("posit<%u,%u>: %llu failures, %.1f s\n", nbits, es, (unsigned long long)g_failures.load(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()); std::fflush(stdout);
	}
};

int main(int argc, char** argv) {
	std::string only;
	for (int i = 1; i < argc; ++i) if (std::strncmp(argv[i], "threads=", 8) == 0) g_threads = unsigned(std::atoi(argv[i] + 8)); else if (std::strncmp(argv[i], "every=", 6) == 0) g_every = u64(std::atoi(argv[i] + 6)); else if (std::strncmp(argv[i], "parts=", 6) == 0) g_parts = u64(std::atoi(argv[i] + 6)); else only = argv[i];
	if (!posit_batch::available()) { std::printf("this machine has no AVX2\n"); return 0; }
	// compiled with -DSIZE=8, 16 or 32 the program knows only that size
#if !defined(SIZE) || SIZE == 8
	if (only.empty() || only == "8") { Check<8, 0>::all(); Check<8, 1>::all(); Check<8, 2>::all(); Check<8, 3>::all(); }
#endif
#if !defined(SIZE) || SIZE == 16
	if (only.empty() || only == "16") { Check<16, 0>::all(); Check<16, 1>::all(); Check<16, 2>::all(); Check<16, 3>::all(); }
#endif
#if !defined(SIZE) || SIZE == 32
	if (only.empty() || only == "32") { Check<32, 2>::all(); Check<32, 0>::all(); Check<32, 1>::all(); Check<32, 3>::all(); }
#endif
	std::printf("%s\n", g_failures ? "FAILED" : "vector codec identical");
	return g_failures ? 1 : 0;
}
