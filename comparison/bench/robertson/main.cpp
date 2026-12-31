// Project 2: Robertson kinetics. Prints one JSON line per number type.
//
// Accuracy against the float64 run of the same algorithm on the same time grid:
//   err_y1, err_y2  RMS relative error over the whole grid, 15 decades of time
//   max_err         the largest relative error of y1, y2 and y3 anywhere on the grid
//   mass            the largest |y1 + y2 + y3 - 1|: the scheme conserves mass, rounding does not
//   ok              fraction of the grid where all three components are within 10 percent
// Speed: ns per solver step on one pinned core, over a fixed number of steps.
#include "../common/posit_lib.hpp"
#include "../common/harness.hpp"
#include "robertson.hpp"

using namespace harness;

static int g_steps = 500;     // steps per solve
static int g_solves = 40;     // solves per timing repetition
static int g_reps  = 5;

static std::vector<robertson::State<double>> reference() {
	const robertson::Grid<double> g(g_steps);
	auto s = robertson::initial<double>();
	std::vector<robertson::State<double>> ref;
	for (const double& h : g.h) { s = robertson::step(s, h, g); ref.push_back(s); }
	return ref;
}

static double relative(double got, double want) {
	if (got == want) return 0.0;   // y3 is exactly 0 after the first step
	const double e = std::fabs(got - want) / std::fabs(want);
	return std::isfinite(e) ? e : 1e30;
}

template<class R>
void run(const std::vector<robertson::State<double>>& ref) {
	const robertson::Grid<R> g(g_steps);

	robertson::State<R> end{};
	const Timing t = time_it([&] {
		for (int k = 0; k < g_solves; ++k) {
			auto s = robertson::initial<R>();
			for (const R& h : g.h) s = robertson::step(s, h, g);
			end = s;
			do_not_optimize(end);
		}
	}, g_reps, double(g_steps) * g_solves);

	Digest d;
	auto s = robertson::initial<R>();
	double sum1 = 0, sum2 = 0, worst = 0, mass = 0;
	int ok = 0;
	for (std::size_t i = 0; i < g.h.size(); ++i) {
		s = robertson::step(s, g.h[i], g);
		d.add(raw_bits(s.y1)); d.add(raw_bits(s.y2)); d.add(raw_bits(s.y3));
		const double e1 = relative(double(s.y1), ref[i].y1);
		const double e2 = relative(double(s.y2), ref[i].y2);
		const double e3 = relative(double(s.y3), ref[i].y3);
		sum1 += e1 * e1; sum2 += e2 * e2;
		const double e = std::max(e1, std::max(e2, e3));
		worst = std::max(worst, e);
		if (e <= 0.1) ++ok;
		const double m = std::fabs(double(s.y1) + double(s.y2) + double(s.y3) - 1.0);
		mass = std::max(mass, std::isfinite(m) ? m : 1e30);
	}
	const double n = double(g.h.size());
	Json().s("project", "robertson").s("lib", lib_name()).s("type", type_name_of<R>())
	      .n("steps", g_steps).n("ns_step", t.min_ns).n("ns_step_median", t.median_ns).n("cycles_step", t.cycles).n("instr_step", t.instructions).n("misses_step", t.branch_misses)
	      .n("ns_op", t.min_ns / robertson::ops_per_step)
	      .n("err_y1", std::sqrt(sum1 / n)).n("err_y2", std::sqrt(sum2 / n))
	      .n("max_err", worst).n("mass", mass).n("ok", ok / n)
	      .n("y1_end", double(s.y1)).n("y2_end", double(s.y2)).hex("digest", d.h).print();
}

template<unsigned nbits, unsigned es, class Reference>
void run_posit(const Reference& ref) { if constexpr (has_format<nbits, es>) run<pt<nbits, es>>(ref); }

int main(int argc, char** argv) {
	pin_to(int(arg(argc, argv, "cpu", 4)));
	g_steps  = int(arg(argc, argv, "steps", g_steps));
	g_solves = int(arg(argc, argv, "solves", g_solves));
	g_reps   = int(arg(argc, argv, "reps", g_reps));
	const auto ref = reference();

	run<double>(ref);
	run<float>(ref);
#if defined(__FLT16_MANT_DIG__)
	run<_Float16>(ref);
#endif
	run_posit<8, 0>(ref);  run_posit<8, 1>(ref);  run_posit<8, 2>(ref);
	run_posit<16, 1>(ref); run_posit<16, 2>(ref);
	run_posit<32, 2>(ref);
#if defined(HAS_UNPACKED)
	run<upt<8, 0>>(ref);  run<upt<8, 1>>(ref);  run<upt<8, 2>>(ref);
	run<upt<16, 1>>(ref); run<upt<16, 2>>(ref);
	run<upt<32, 2>>(ref);
#endif
	if (arg(argc, argv, "all", 0) != 0) {   // the es sweep
		run_posit<16, 0>(ref); run_posit<16, 3>(ref);
		run_posit<32, 0>(ref); run_posit<32, 1>(ref); run_posit<32, 3>(ref);
#if defined(HAS_UNPACKED)
		run<upt<16, 0>>(ref); run<upt<16, 3>>(ref);
		run<upt<32, 0>>(ref); run<upt<32, 1>>(ref); run<upt<32, 3>>(ref);
#endif
	}
	return 0;
}
