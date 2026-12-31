// The variants that round less often (batch/approximate.hpp, and a loop that computes in doubles and stores posits): how
// much faster they are than the functions with the bits of posit arithmetic, and how far both are off the true value.
// One JSON line per case:
//   ns, ns_approx            time per element, term, product or step, one pinned core; cycles likewise
//   off, off_approx          fraction of the results that are not the posit nearest to the true value
//   err, err_approx, err_min mean |error| divided by the mean |true value|; err_min if every result were the nearest posit
// "True" is the formula in long double, from the same posits. For products of matrices the exact way is the nearest posit.
// usage: approximate_fork [cpu=4] [reps=30]
#include <random>
#include <tuple>
#include <universal/number/posit/batch.hpp>
#include <universal/number/posit/unpacked.hpp>
#include <universal/number/posit/batch/approximate.hpp>
#include "../common/harness.hpp"
#include "../lorenz/lorenz.hpp"

using namespace harness;
using namespace sw::universal;
namespace exact = sw::universal::posit_batch;
namespace fast = sw::universal::posit_approximate;
using wide = long double;

static int g_reps = 30;

// how far results are off the true values
struct Errors {
	double off = 0, sum = 0, size = 0, n = 0;
	template<class P> void add(const P& got, wide want) {
		off += got != P(want);
		sum += double(std::fabs(wide(double(got)) - want));
		size += double(std::fabs(want));
		++n;
	}
	double share() const { return off / n; }
	double error() const { return sum / size; }
};
template<class P> double least_error(const std::vector<wide>& want) {
	Errors e;
	for (wide w : want) e.add(P(w), w);
	return e.error();
}

template<class P, class Exact, class Fast>
void report(const char* name, double units, const std::vector<wide>& want, const std::vector<P>& out, Exact run_exact, Fast run_fast) {
	Errors e, a;
	run_exact();
	for (std::size_t i = 0; i < want.size(); ++i) e.add(out[i], want[i]);
	run_fast();
	for (std::size_t i = 0; i < want.size(); ++i) a.add(out[i], want[i]);
	const int inner = std::max(1, int(2e5 / units));   // long enough for the clock
	const auto timed = [&](auto& f) { return time_it([&] { for (int k = 0; k < inner; ++k) { f(); do_not_optimize(out[0]); } }, g_reps, units * inner); };
	const Timing te = timed(run_exact), ta = timed(run_fast);
	Json().s("project", "approximate").s("type", "posit" + std::to_string(P::nbits) + "es" + std::to_string(P::es)).s("case", name)
	      .n("ns", te.min_ns).n("ns_approx", ta.min_ns).n("cycles", te.cycles).n("cycles_approx", ta.cycles)
	      .n("off", e.share()).n("off_approx", a.share()).n("err", e.error()).n("err_approx", a.error()).n("err_min", least_error<P>(want)).print();
}

struct Adam {
	template<typename X, typename C> static auto of(const X& w, const X& m, const X& v, const X& g, const C& b1, const C& c1, const C& b2, const C& c2, const C& rate, const C& small) {
		using std::sqrt; using sw::universal::sqrt;
		const X mean = m * b1 + g * c1, square = v * b2 + g * g * c2;
		return std::tuple<X, X, X>(w - mean * rate / (sqrt(square) + small), mean, square);
	}
};

template<unsigned nbits, unsigned es>
void formulas() {
	using P = posit<nbits, es>;
	using N1 = fast::native_for<P>;
	constexpr std::size_t N = 4096;
	std::mt19937_64 g(1);
	std::normal_distribution<double> normal(0.0, 1.0);
	std::vector<P> x(N), w(N), m(N), v(N), y(N), r(N), m2(N), v2(N);
	for (std::size_t i = 0; i < N; ++i) {
		x[i] = P(normal(g)); y[i] = P(normal(g));
		w[i] = P(0.3 * normal(g)); m[i] = P(0.01 * normal(g)); v[i] = P(1e-3 * std::fabs(normal(g)));
	}
	const auto n1 = [](const P& p) { return N1(double(p)); };
	const auto l = [](const P& p) { return wide(double(p)); };
	std::vector<wide> want(N);

	const P mean(0.1), scale(1.3), shift(-0.2);
	for (std::size_t i = 0; i < N; ++i) want[i] = (l(x[i]) - l(mean)) * l(scale) + l(shift);
	report("normalize", N, want, r,
		[&] { exact::transform(N, [=](const auto& a) { return (a - mean) * scale + shift; }, r.data(), x.data()); },
		[&, mean = n1(mean), scale = n1(scale), shift = n1(shift)] { fast::transform(N, [=](const auto& a) { return (a - mean) * scale + shift; }, r.data(), x.data()); });

	const P b1(0.9), c1(0.1), b2(0.99), c2(0.01), rate(1e-2), small(1e-4);
	for (std::size_t i = 0; i < N; ++i) want[i] = std::get<0>(Adam::of<wide, wide>(l(w[i]), l(m[i]), l(v[i]), l(x[i]), l(b1), l(c1), l(b2), l(c2), l(rate), l(small)));
	report("adam", N, want, r,
		[&] { exact::transform(N, [=](const auto& a, const auto& b, const auto& c, const auto& d) { return Adam::of(a, b, c, d, b1, c1, b2, c2, rate, small); }, std::tuple(r.data(), m2.data(), v2.data()), w.data(), m.data(), v.data(), x.data()); },
		[&, b1 = n1(b1), c1 = n1(c1), b2 = n1(b2), c2 = n1(c2), rate = n1(rate), small = n1(small)] {
			fast::transform(N, [=](const auto& a, const auto& b, const auto& c, const auto& d) { return Adam::of(a, b, c, d, b1, c1, b2, c2, rate, small); }, std::tuple(r.data(), m2.data(), v2.data()), w.data(), m.data(), v.data(), x.data()); });

	// 256 squared distances of 256 numbers. Exact: terms rounded as posits do, sum in the quire
	{
		constexpr std::size_t K = 256, S = 256;
		std::vector<P> a(K * S), b(K * S), s(S), term(K);
		for (auto& e : a) e = P(normal(g));
		for (auto& e : b) e = P(normal(g));
		std::vector<wide> sums(S);
		for (std::size_t i = 0; i < K * S; ++i) { const wide d = l(a[i]) - l(b[i]); sums[i / K] += d * d; }
		report("distance", K * S, sums, s,
			[&] { for (std::size_t i = 0; i < S; ++i) {
				exact::transform(K, [](const auto& p, const auto& q) { const auto d = p - q; return d * d; }, term.data(), a.data() + i * K, b.data() + i * K);
				s[i] = exact::fused_sum(K, term.data());
			} },
			[&] { for (std::size_t i = 0; i < S; ++i) s[i] = P(fast::sum(K, [](const auto& p, const auto& q) { const auto d = p - q; return d * d; }, a.data() + i * K, b.data() + i * K)); });
	}
}

// one step of Lorenz: posits after every operation, against doubles inside the step and posits between steps
template<unsigned nbits, unsigned es>
void steps() {
	using P = posit<nbits, es>;
	using U = unpacked<P>;
	constexpr int N = 5000;
	std::vector<lorenz::State<P>> from;
	const lorenz::Model<U> mu(0.01);
	const lorenz::Model<P> mp(0.01);
	lorenz::Model<double> md(0.01);
	lorenz::Model<wide> ml(0.01);
	// the constants of all three are the same posits
	const auto constants = [&](auto& to) {
		using R = std::remove_reference_t<decltype(to.a)>;
		to.a = R(double(mp.a)); to.b = R(double(mp.b)); to.c = R(double(mp.c)); to.h = R(double(mp.h)); to.h2 = R(double(mp.h2)); to.h6 = R(double(mp.h6));
	};
	constants(md); constants(ml);
	auto s = lorenz::initial<double>();
	const lorenz::Model<double> path(0.01);
	for (int i = 0; i < N; ++i) { from.push_back(lorenz::cast<P>(s)); s = lorenz::rk4_step(s, path); }
	std::vector<wide> want;
	for (const auto& f : from) {
		const auto t = lorenz::rk4_step(lorenz::State<wide>{ wide(double(f.x)), wide(double(f.y)), wide(double(f.z)) }, ml);
		want.push_back(t.x); want.push_back(t.y); want.push_back(t.z);
	}
	std::vector<P> out(3 * N);
	Errors e, a;
	for (int i = 0; i < N; ++i) {
		const auto x = lorenz::rk4_step(lorenz::State<U>{ U(from[i].x), U(from[i].y), U(from[i].z) }, mu);
		const auto y = lorenz::rk4_step(lorenz::State<double>{ double(from[i].x), double(from[i].y), double(from[i].z) }, md);
		e.add(x.x.pack(), want[3 * i]); e.add(x.y.pack(), want[3 * i + 1]); e.add(x.z.pack(), want[3 * i + 2]);
		a.add(P(y.x), want[3 * i]); a.add(P(y.y), want[3 * i + 1]); a.add(P(y.z), want[3 * i + 2]);
	}
	const Timing te = time_it([&] { auto q = lorenz::initial<U>(); for (int i = 0; i < N; ++i) q = lorenz::rk4_step(q, mu); do_not_optimize(q); }, g_reps, N);
	const Timing ta = time_it([&] {
		auto q = lorenz::initial<P>();
		for (int i = 0; i < N; ++i) {
			const auto y = lorenz::rk4_step(lorenz::State<double>{ double(q.x), double(q.y), double(q.z) }, md);
			q = lorenz::State<P>{ P(y.x), P(y.y), P(y.z) };
		}
		do_not_optimize(q);
	}, g_reps, N);
	Json().s("project", "approximate").s("type", "posit" + std::to_string(nbits) + "es" + std::to_string(es)).s("case", "lorenz step")
	      .n("ns", te.min_ns).n("ns_approx", ta.min_ns).n("cycles", te.cycles).n("cycles_approx", ta.cycles)
	      .n("off", e.share()).n("off_approx", a.share()).n("err", e.error()).n("err_approx", a.error()).n("err_min", least_error<P>(want)).print();
}

// products of matrices with sums in floats, only for 16 bits. cancel: the terms nearly cancel, to about a hundredth of their size
template<unsigned es>
void products(const char* name, std::size_t n, bool cancel) {
	using P = posit<16, es>;
	std::mt19937_64 g(1);
	std::normal_distribution<double> normal(0.0, 0.5);
	std::vector<P> a(n * n), b(n * n), out(n * n);                  // b is stored transposed
	for (auto& x : a) x = P(normal(g));
	for (auto& x : b) x = P(normal(g));
	if (cancel) for (std::size_t i = 0; i < n; ++i) for (std::size_t k = 0; k < n / 2; ++k) {
		a[i * n + k + n / 2] = a[i * n + k];
		b[i * n + k + n / 2] = P(-double(b[i * n + k]) + 0.01 * normal(g));
	}
	const auto to_doubles = [](const std::vector<P>& from) { std::vector<double> to; for (const P& p : from) to.push_back(double(p)); return to; };
	const auto da = to_doubles(a), db = to_doubles(b);
	std::vector<wide> want(n * n);
	for (std::size_t i = 0; i < n; ++i) for (std::size_t j = 0; j < n; ++j) {
		wide s = 0;
		for (std::size_t k = 0; k < n; ++k) s += da[i * n + k] * db[j * n + k];   // the products are exact
		want[i * n + j] = s;
	}
	const exact::matrix_view<P> left{ a.data(), std::ptrdiff_t(n), 1 }, right{ b.data(), 1, std::ptrdiff_t(n) };
	const int reps = g_reps;
	g_reps = std::max(3, reps / 3);
	report(name, double(n) * double(n) * double(n), want, out,
		[&] { exact::matmul(n, n, n, left, right, static_cast<const P*>(nullptr), out.data(), n); },
		[&] { fast::matmul(n, n, n, left, right, static_cast<const P*>(nullptr), out.data(), n); });
	g_reps = reps;
}

template<unsigned nbits, unsigned es> void run() { formulas<nbits, es>(); steps<nbits, es>(); }

int main(int argc, char** argv) {
	pin_to(int(arg(argc, argv, "cpu", 4)));
	g_reps = int(arg(argc, argv, "reps", g_reps));
	run<8, 0>(); run<8, 1>(); run<8, 2>(); run<16, 1>(); run<16, 2>(); run<32, 2>();
	products<1>("matrix 256", 256, false);           products<2>("matrix 256", 256, false);
	products<1>("matrix 1000", 1000, false);         products<2>("matrix 1000", 1000, false);
	products<1>("matrix 256, cancelling", 256, true); products<2>("matrix 256, cancelling", 256, true);
	return 0;
}
