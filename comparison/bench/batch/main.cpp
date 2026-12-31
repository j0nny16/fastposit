// main.cpp: speed of the vectorized matrix products (batch/products.hpp), one thread, against the quire.
// Every case computes out = a b^T with normally distributed operands, decoding and packing included.
// Then operations, functions and formulas on arrays of 4096 and of a million elements, and dot products of 1000 and of 32
// terms, against a loop over single posits. A name with ~ rounds less often than posits do: see batch/approximate.hpp.
// Products of matrices of 16-bit posits also in floats, as posit_approximate::matmul computes them: form "approximate".
// usage: batch_fork [type=p8es2] [part=matrices|arrays] [json=file]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <tuple>
#include <vector>
#include <universal/number/posit/batch.hpp>
#include <universal/number/posit/batch/approximate.hpp>
#include "../common/harness.hpp"
using namespace sw::universal;
using clk = std::chrono::steady_clock;

struct Shape { const char* name; std::size_t rows, columns, K; };
static const Shape shapes[] = {
	{ "conv1 5x5x1->6", 64 * 28 * 28 / 4, 6, 25 }, { "conv2 5x5x6->16", 64 * 100, 16, 150 }, { "linear 400->120", 64, 120, 400 },
	{ "linear 84->10", 64, 10, 84 }, { "matrix 256", 256, 256, 256 }, { "matrix 1000", 1000, 1000, 1000 } };

template<unsigned nbits, unsigned es, typename Real>
static void run(const char* type, const std::string& only, FILE* json) {
	using P = posit<nbits, es>;
	if (!only.empty() && only != type) return;
	for (const Shape& s : shapes) for (const bool stream : { false, true }) {
		std::mt19937_64 g(1);
		std::normal_distribution<double> normal(0.0, 0.5);
		std::vector<P> a(s.rows * s.K), b(s.columns * s.K), out(s.rows * s.columns);
		for (auto& x : a) x = P(normal(g));
		for (auto& x : b) x = P(normal(g));
		std::vector<std::ptrdiff_t> ar(s.rows), br(s.columns), k(s.K), cr(s.rows);
		for (std::size_t i = 0; i < s.rows; ++i) { ar[i] = std::ptrdiff_t(i * s.K); cr[i] = std::ptrdiff_t(i * s.columns); }
		for (std::size_t i = 0; i < s.columns; ++i) br[i] = std::ptrdiff_t(i * s.K);
		for (std::size_t i = 0; i < s.K; ++i) k[i] = std::ptrdiff_t(i);
		std::vector<Real> da(a.size());
		posit_batch::statistics count;
		const double macs = double(s.rows) * double(s.columns) * double(s.K);
		double best = 1e30, cycles = 1e30, decode = 0, pack = 0;
		harness::warm_up();
		const int repeats = macs > 1e8 ? 3 : 15;
		for (int r = 0; r < repeats; ++r) {
			count = {};
			const double c0 = harness::thread_counters().read().cycles;
			const auto t0 = clk::now();
			const posit_batch::extent range_a = posit_batch::extent_of(a.data(), a.size()), range_b = posit_batch::extent_of(b.data(), b.size());
			posit_batch::decode(a.data(), a.size(), da.data());
			const auto t1 = clk::now();
			auto t2 = t1;
			if (stream) posit_batch::multiply<nbits, es, std::uint8_t, Real>({ da.data(), ar.data(), k.data() }, range_a, s.rows, { b.data(), br.data(), k.data() }, range_b, s.columns, s.K, nullptr, { out.data(), cr.data(), 1 }, &count);
			else {
				const posit_batch::products<nbits, es, std::uint8_t, Real> p({ b.data(), br.data(), k.data() }, range_b, s.columns, s.K);
				t2 = clk::now();
				p.run({ da.data(), ar.data(), k.data() }, range_a, 0, s.rows, { out.data(), cr.data(), 1 }, &count);
			}
			const auto t3 = clk::now();
			cycles = std::min(cycles, harness::thread_counters().read().cycles - c0);
			const double t = std::chrono::duration<double>(t3 - t0).count();
			if (t < best) { best = t; decode = std::chrono::duration<double>(t1 - t0).count(); pack = std::chrono::duration<double>(t2 - t1).count(); }
		}
		const double open = double(count.compensated) / double(count.entries);
		std::printf("%-8s %-6s %-8s %-16s %8.3f ms %7.2f GMAC/s %8.4f ns/MAC  decode %4.1f %%  pack %4.1f %%  past stage 1 %8.5f %%\n", type, sizeof(Real) == 4 ? "float" : "double",
			stream ? "blocks" : "packed", s.name, best * 1e3, macs / best * 1e-9, best / macs * 1e9, 100 * decode / best, 100 * pack / best, 100 * open);
		if (json) std::fprintf(json, "{\"bench\":\"batch\",\"type\":\"%s\",\"real\":\"%s\",\"form\":\"%s\",\"shape\":\"%s\",\"ns_per_mac\":%.6g,\"cycles_per_mac\":%.6g,\"open\":%.6g}\n", type, sizeof(Real) == 4 ? "float" : "double", stream ? "blocks" : "packed", s.name, best / macs * 1e9, cycles / macs, open);
	}
}
// the same shapes with sums in floats: a few results differ
template<unsigned nbits, unsigned es>
static void run_approximate(const char* type, const std::string& only, FILE* json) {
	using P = posit<nbits, es>;
	if (!only.empty() && only != type) return;
	for (const Shape& s : shapes) {
		std::mt19937_64 g(1);
		std::normal_distribution<double> normal(0.0, 0.5);
		std::vector<P> a(s.rows * s.K), b(s.columns * s.K), out(s.rows * s.columns), exact(s.rows * s.columns);
		for (auto& x : a) x = P(normal(g));
		for (auto& x : b) x = P(normal(g));
		const posit_batch::matrix_view<P> left{ a.data(), std::ptrdiff_t(s.K), 1 }, right{ b.data(), 1, std::ptrdiff_t(s.K) };       // b is stored transposed
		const double macs = double(s.rows) * double(s.columns) * double(s.K);
		double best = 1e30;
		for (int r = 0, repeats = macs > 1e8 ? 3 : 15; r < repeats; ++r) {
			const auto t0 = clk::now();
			posit_approximate::matmul(s.rows, s.columns, s.K, left, right, static_cast<const P*>(nullptr), out.data(), s.columns);
			best = std::min(best, std::chrono::duration<double>(clk::now() - t0).count());
		}
		posit_batch::matmul(s.rows, s.columns, s.K, left, right, static_cast<const P*>(nullptr), exact.data(), s.columns);
		std::size_t differ = 0;
		for (std::size_t i = 0; i < out.size(); ++i) differ += out[i] != exact[i];
		std::printf("%-8s float  approximate %-16s %8.3f ms %7.2f GMAC/s %8.4f ns/MAC  %5.2f %% of the results differ\n", type, s.name, best * 1e3, macs / best * 1e-9, best / macs * 1e9, 100.0 * double(differ) / double(out.size()));
		if (json) std::fprintf(json, "{\"bench\":\"batch\",\"type\":\"%s\",\"real\":\"float\",\"form\":\"approximate\",\"shape\":\"%s\",\"ns_per_mac\":%.6g,\"differ\":%.6g}\n", type, s.name, best / macs * 1e9, double(differ) / double(out.size()));
	}
}
template<class F> static double per_element(std::size_t n, F f) {
	double best = 1e30;
	const int calls = n > 100000 ? 1 : 25;
	for (int r = 0; r < 40; ++r) {
		const auto t0 = clk::now();
		for (int k = 0; k < calls; ++k) { f(); __asm__ volatile("" ::: "memory"); }
		best = std::min(best, std::chrono::duration<double>(clk::now() - t0).count() / calls / double(n) * 1e9);
	}
	return best;
}

// Formulas for posits, strips of arrays and native numbers: a layer that normalizes, and Adam's update of a weight
struct Normalize {
	template<typename X, typename C> static auto of(const X& x, const C& mean, const C& scale, const C& shift) { return (x - mean) * scale + shift; }
};
struct Adam {
	template<typename X, typename C> static auto of(const X& w, const X& m, const X& v, const X& g, const C& b1, const C& c1, const C& b2, const C& c2, const C& rate, const C& small) {
		using std::sqrt; using sw::universal::sqrt;
		const X mean = m * b1 + g * c1, square = v * b2 + g * g * c2;
		return std::tuple<X, X, X>(w - mean * rate / (sqrt(square) + small), mean, square);
	}
};

// Operations on arrays: ns per element of the function for arrays, and of the loop over single posits, in the same order of memory
template<unsigned nbits, unsigned es>
static void arrays(const char* type, std::size_t N, const std::string& only, FILE* json) {
	using P = posit<nbits, es>;
	if (!only.empty() && only != type) return;
	std::mt19937_64 g(1);
	std::normal_distribution<double> normal(0.0, 1.0);
	std::vector<P> a(N), b(N), c(N), r(N), m(N), v(N), w(N), positive(N);
	std::vector<float> f(N), f2(N);
	std::vector<posit<16, 2>> h(N);
	for (std::size_t i = 0; i < N; ++i) {
		a[i] = P(normal(g)); b[i] = P(normal(g)); c[i] = P(normal(g)); f[i] = float(normal(g));
		w[i] = P(0.3 * normal(g)); m[i] = P(0.01 * normal(g)); v[i] = P(1e-3 * std::fabs(normal(g))); positive[i] = P(std::fabs(normal(g)));
	}
	namespace batch = sw::universal::posit_batch;
	const P s(0.5), mean(0.1), scale(1.3), shift(-0.2), b1(0.9), c1(0.1), b2(0.99), c2(0.01), rate(1e-2), small(1e-4);
	std::printf("%-8s %zu elements, ns for each: array / loop over single posits\n", type, N);
	auto report = [&](const char* op, std::size_t n, auto on_array, auto single) {
		const double t = per_element(n, on_array), u = per_element(n, [&] { for (std::size_t i = 0; i < n; ++i) single(i); });
		std::printf("  %-12s %7.3f %7.3f   %5.1f\n", op, t, u, u / t);
		if (json) std::fprintf(json, "{\"bench\":\"array\",\"type\":\"%s\",\"n\":%zu,\"op\":\"%s\",\"ns\":%.6g,\"single\":%.6g}\n", type, N, op, t, u);
	};
	report("add", N, [&] { batch::add(N, a.data(), b.data(), r.data()); }, [&](std::size_t i) { r[i] = a[i] + b[i]; });
	report("mul", N, [&] { batch::mul(N, a.data(), b.data(), r.data()); }, [&](std::size_t i) { r[i] = a[i] * b[i]; });
	report("div", N, [&] { batch::div(N, a.data(), b.data(), r.data()); }, [&](std::size_t i) { r[i] = a[i] / b[i]; });
	report("div_value", N, [&] { batch::div(N, a.data(), s, r.data()); }, [&](std::size_t i) { r[i] = a[i] / s; });
	report("sqrt", N, [&] { batch::sqrt(N, positive.data(), r.data()); }, [&](std::size_t i) { r[i] = sqrt(positive[i]); });
	report("axpy", N, [&] { batch::fma(N, a.data(), s, c.data(), r.data()); }, [&](std::size_t i) { r[i] = fma(a[i], s, c[i]); });
	report("fmma", N, [&] { batch::fmma(N, a.data(), s, c.data(), s, r.data()); }, [&](std::size_t i) { r[i] = fmma(a[i], s, c[i], s); });
	report("from_float", N, [&] { batch::convert(N, f.data(), r.data()); }, [&](std::size_t i) { r[i] = P(f[i]); });
	report("to_float", N, [&] { batch::convert(N, a.data(), f2.data()); }, [&](std::size_t i) { f2[i] = float(a[i]); });
	if constexpr (nbits != 16 || es != 2) report("to_p16es2", N, [&] { batch::convert(N, a.data(), h.data()); }, [&](std::size_t i) { h[i] = posit<16, 2>(a[i]); });
	report("exp", N, [&] { batch::exp(N, a.data(), r.data()); }, [&](std::size_t i) { r[i] = exp(a[i]); });
	report("log", N, [&] { batch::log(N, positive.data(), r.data()); }, [&](std::size_t i) { r[i] = log(positive[i]); });
	report("sin", N, [&] { batch::sin(N, a.data(), r.data()); }, [&](std::size_t i) { r[i] = sin(a[i]); });
	report("tanh", N, [&] { batch::tanh(N, a.data(), r.data()); }, [&](std::size_t i) { r[i] = tanh(a[i]); });
	report("pow", N, [&] { batch::pow(N, positive.data(), b.data(), r.data()); }, [&](std::size_t i) { r[i] = pow(positive[i], b[i]); });
	const auto normalize = [=](const auto& x) { return Normalize::of(x, mean, scale, shift); };
	report("normalize", N, [&] { batch::transform(N, normalize, r.data(), a.data()); }, [&](std::size_t i) { r[i] = normalize(a[i]); });
	// the state is not written back: every run computes the same
	std::vector<P> w2(N), m2(N), v2(N);
	const auto adam = [=](const auto& weight, const auto& m1, const auto& m2nd, const auto& gradient) { return Adam::of(weight, m1, m2nd, gradient, b1, c1, b2, c2, rate, small); };
	const auto adam_single = [&](std::size_t i) { std::tie(w2[i], m2[i], v2[i]) = adam(w[i], m[i], v[i], c[i]); };
	report("adam", N, [&] { batch::transform(N, adam, std::tuple(w2.data(), m2.data(), v2.data()), w.data(), m.data(), v.data(), c.data()); }, adam_single);
	{	// the same formulas, rounded only at the end: other results
		namespace fast = sw::universal::posit_approximate;
		using N1 = fast::native_for<P>;
		const auto to = [](const P& p) { return N1(double(p)); };
		report("normalize~", N, [&, mean = to(mean), scale = to(scale), shift = to(shift)] { fast::transform(N, [=](const auto& x) { return (x - mean) * scale + shift; }, r.data(), a.data()); }, [&](std::size_t i) { r[i] = normalize(a[i]); });
		report("adam~", N, [&, b1 = to(b1), c1 = to(c1), b2 = to(b2), c2 = to(c2), rate = to(rate), small = to(small)] {
			fast::transform(N, [=](const auto& weight, const auto& m1, const auto& m2nd, const auto& gradient) { return Adam::of(weight, m1, m2nd, gradient, b1, c1, b2, c2, rate, small); },
				std::tuple(w2.data(), m2.data(), v2.data()), w.data(), m.data(), v.data(), c.data());
		}, adam_single);
	}
	if (N < 1000) return;
	for (const std::size_t n : { std::size_t(1000), std::size_t(32) }) {
		report(n == 32 ? "dot_32" : "dot_1000", n, [&] { r[0] = batch::fdp(n, a.data(), b.data()); }, [&, sum = P(0)](std::size_t i) mutable { sum = i == 0 ? a[0] * b[0] : sum + a[i] * b[i]; r[0] = sum; });
	}
}
int main(int argc, char** argv) {
	std::string only, part; FILE* json = nullptr;
	for (int i = 1; i < argc; ++i) {
		const std::string s = argv[i];
		if (s.rfind("type=", 0) == 0) only = s.substr(5);
		else if (s.rfind("part=", 0) == 0) part = s.substr(5);
		else if (s.rfind("json=", 0) == 0) json = std::fopen(argv[i] + 5, "w");
	}
	if (part != "arrays") {
		run<8, 0, float>("p8es0", only, json); run<8, 0, double>("p8es0", only, json); run<8, 1, double>("p8es1", only, json); run<8, 2, double>("p8es2", only, json);
		run<16, 1, double>("p16es1", only, json); run<16, 2, double>("p16es2", only, json); run<32, 2, double>("p32es2", only, json);
		run_approximate<16, 1>("p16es1", only, json); run_approximate<16, 2>("p16es2", only, json);
	}
	if (part != "matrices") for (const std::size_t n : { std::size_t(4096), std::size_t(1000000) }) {
		arrays<8, 0>("p8es0", n, only, json); arrays<8, 2>("p8es2", n, only, json); arrays<16, 1>("p16es1", n, only, json); arrays<16, 2>("p16es2", n, only, json); arrays<32, 2>("p32es2", n, only, json);
	}
	if (json) std::fclose(json);
}
