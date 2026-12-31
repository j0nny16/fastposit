// Microbenchmarks: ns per single operation on one pinned core, for every operation PositNN and the
// numerical projects use. Operands are the same random numbers for every library, and the digest
// of the results shows whether two libraries computed the same bits.
//
//   dist=near1  |x| log-uniform in [2^-3, 2^3), where posits carry the most fraction bits
//   dist=wide   uniformly random encodings, every regime length equally often per bit pattern
//
// micro op=mul type=posit16es1 dist=near1 budget=1 measures one case, for perf
#include <random>
#include "../common/posit_lib.hpp"
#include "../common/harness.hpp"

using namespace harness;

static double g_budget = 0.02;   // seconds per measurement
static std::string g_op, g_type, g_dist;   // op=mul,div type=posit16es1 dist=near1: measure only these
static constexpr std::size_t N = 1024;

template<class P, class F, class Out>
void measure(const char* op, const char* dist, F&& body, std::vector<Out>& out, double units) {
	if (!g_op.empty() && ("," + g_op + ",").find("," + std::string(op) + ",") == std::string::npos) return;
	auto t0 = clock::now();
	body();                                     // warm up and calibrate
	const double once = std::max(seconds_since(t0), 1e-7);
	const int reps = std::max(5, std::min(2000000, int(g_budget / once)));
	const Timing t = time_it([&] { body(); do_not_optimize(out[0]); }, reps, units);
	Digest d;
	for (const Out& x : out) d.add(raw_bits(x));
	Json().s("project", "micro").s("lib", lib_name()).s("type", type_name_of<P>()).s("dist", dist).s("op", op)
	      .n("ns", t.min_ns).n("ns_median", t.median_ns).n("cycles", t.cycles).n("instr", t.instructions).n("misses", t.branch_misses).hex("digest", d.h).print();
}

template<class P, unsigned nbits>
void run(const char* dist) {
	if ((!g_type.empty() && g_type != type_name_of<P>()) || (!g_dist.empty() && g_dist != dist)) return;
	std::mt19937_64 rng(12345 + nbits);
	std::uniform_real_distribution<double> ex(-3.0, 3.0);
	std::vector<P> as(N), bs(N), cs(N), positives(N), outs(N);
	std::vector<double> ds(N), douts(N);
	std::vector<float> fs(N), fouts(N);
	// pointers of their own: a posit of bytes may overlap anything, and compilers would fetch the vectors' again after every store
	P* const a = as.data(); P* const b = bs.data(); P* const c = cs.data(); P* const positive = positives.data(); P* const out = outs.data();
	double* const d = ds.data(); double* const dout = douts.data();
	float* const f = fs.data(); float* const fout = fouts.data();
	const bool wide = dist[0] == 'w';
	auto draw = [&]() -> P {
		if (wide) {   // a random encoding, through its double value: exact for nbits <= 32
			for (;;) {
				const std::uint64_t u = rng() & ((nbits == 64) ? ~0ull : ((1ull << nbits) - 1ull));
				P p;
#if defined(POSIT_LIB_OLD)
				p.set_raw_bits(u);
#else
				p.setbits(u);
#endif
				if (!p.isnar() && !p.iszero()) return p;
			}
		}
		const double m = std::exp2(ex(rng));
		return P((rng() & 1u) ? -m : m);
	};
	for (std::size_t i = 0; i < N; ++i) { a[i] = draw(); b[i] = draw(); c[i] = draw(); d[i] = std::exp2(ex(rng)) * ((rng() & 1u) ? -1 : 1); f[i] = float(d[i]); }

	for (std::size_t i = 0; i < N; ++i) positive[i] = a[i].isneg() ? -a[i] : a[i];

	measure<P>("add", dist, [=] { for (std::size_t i = 0; i < N; ++i) out[i] = a[i] + b[i]; }, outs, N);
	measure<P>("sub", dist, [=] { for (std::size_t i = 0; i < N; ++i) out[i] = a[i] - b[i]; }, outs, N);
	measure<P>("mul", dist, [=] { for (std::size_t i = 0; i < N; ++i) out[i] = a[i] * b[i]; }, outs, N);
	measure<P>("div", dist, [=] { for (std::size_t i = 0; i < N; ++i) out[i] = a[i] / b[i]; }, outs, N);
#if !defined(POSIT_FAST_SPECIALIZATION)   // does not compile there
	measure<P>("fma", dist, [=] { for (std::size_t i = 0; i < N; ++i) out[i] = fused_madd(a[i], b[i], c[i]); }, outs, N);
#endif
	measure<P>("sqrt", dist, [=] { for (std::size_t i = 0; i < N; ++i) out[i] = sqrt(positive[i]); }, outs, N);
	{
		std::vector<double> smaller(1);   // only counted: storing a posit would cost more than the comparison
		measure<P>("less", dist, [&] { std::size_t n = 0; for (std::size_t i = 0; i < N; ++i) n += (a[i] < b[i]) ? 1u : 0u; smaller[0] = double(n); }, smaller, N);
	}
	measure<P>("from_double", dist, [=] { for (std::size_t i = 0; i < N; ++i) out[i] = P(d[i]); }, outs, N);
	measure<P>("from_float", dist, [=] { for (std::size_t i = 0; i < N; ++i) out[i] = P(f[i]); }, outs, N);
	measure<P>("to_double", dist, [=] { for (std::size_t i = 0; i < N; ++i) dout[i] = double(a[i]); }, douts, N);
	measure<P>("to_float", dist, [=] { for (std::size_t i = 0; i < N; ++i) fout[i] = float(a[i]); }, fouts, N);
#if !defined(POSIT_LIB_SOFTPOSIT)   // it has none of these
	const P power(1.5);
	measure<P>("reciprocal", dist, [=] { for (std::size_t i = 0; i < N; ++i) out[i] = P(1) / a[i]; }, outs, N);
	measure<P>("exp", dist, [=] { for (std::size_t i = 0; i < N; ++i) out[i] = exp(a[i]); }, outs, N);
	measure<P>("log", dist, [=] { for (std::size_t i = 0; i < N; ++i) out[i] = log(positive[i]); }, outs, N);
	measure<P>("sin", dist, [=] { for (std::size_t i = 0; i < N; ++i) out[i] = sin(a[i]); }, outs, N);
	measure<P>("tanh", dist, [=] { for (std::size_t i = 0; i < N; ++i) out[i] = tanh(a[i]); }, outs, N);
	measure<P>("pow", dist, [=] { for (std::size_t i = 0; i < N; ++i) out[i] = pow(positive[i], power); }, outs, N);
#endif
	// a dependent chain: the latency an iterative algorithm sees
	{
		std::vector<P> one(1);
		measure<P>("chain_muladd", dist, [&] {
			P x = a[0];
			const P half(0.5);
			for (std::size_t i = 0; i < N; ++i) x = x * half + b[i];
			one[0] = x;
		}, one, 2.0 * N);
#if defined(HAS_UNPACKED)
		using U = sw::universal::unpacked<P>;
		measure<U>("chain_muladd", dist, [&] {
			U x(a[0]);
			const U half(P(0.5));
			for (std::size_t i = 0; i < N; ++i) x = x * half + U(b[i]);
			one[0] = x.pack();
		}, one, 2.0 * N);
#endif
#if !defined(POSIT_FAST_SPECIALIZATION)
		measure<P>("quire_dot", dist, [&] { one[0] = quire_dot(a, b, N); }, one, N);
#endif
	}
}

template<unsigned nbits, unsigned es>
void run_posit(const char* dist) { if constexpr (has_format<nbits, es>) run<pt<nbits, es>, nbits>(dist); }

int main(int argc, char** argv) {
	pin_to(int(arg(argc, argv, "cpu", 4)));
	g_budget = arg(argc, argv, "budget", g_budget);
	g_op = arg_text(argc, argv, "op"); g_type = arg_text(argc, argv, "type"); g_dist = arg_text(argc, argv, "dist");
	for (const char* dist : {"near1", "wide"}) {
		run_posit<8, 0>(dist);   run_posit<8, 1>(dist);   run_posit<8, 2>(dist);
		run_posit<16, 1>(dist); run_posit<16, 2>(dist); run_posit<32, 2>(dist);
	}
	return 0;
}
